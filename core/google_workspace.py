import base64
import os
import re
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

from core.appointment_agent import build_appointment_draft
from core.email_agent import validate_email_recipients, validate_email_subject


PROJECT_DIR = Path(__file__).resolve().parent.parent
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.freebusy",
    "https://www.googleapis.com/auth/gmail.send",
]
_MESSAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,500}$")


class CalendarConflictError(RuntimeError):
    pass


def _calendar_id() -> str:
    return os.getenv("GOOGLE_CALENDAR_ID", "primary").strip() or "primary"


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def _google_service(service_name: str, version: str):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError(
            "Google integrations need google-api-python-client, google-auth-oauthlib, "
            "and google-auth-httplib2. Install requirements.txt."
        ) from exc

    client_file = _project_path(
        os.getenv("GOOGLE_OAUTH_CLIENT_FILE", "credentials/google_oauth_client.json")
    )
    if not client_file.is_file():
        raise FileNotFoundError(
            f"Google OAuth client file not found: {client_file}. "
            "Set GOOGLE_OAUTH_CLIENT_FILE in .env."
        )

    token_file = _project_path(
        os.getenv("GOOGLE_TOKEN_FILE", "data/google_token.json")
    )
    credentials = None
    if token_file.is_file():
        credentials = Credentials.from_authorized_user_file(str(token_file), SCOPES)
        if credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())

    if not credentials or not credentials.valid or not credentials.has_scopes(SCOPES):
        flow = InstalledAppFlow.from_client_secrets_file(str(client_file), SCOPES)
        credentials = flow.run_local_server(port=0)

    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(credentials.to_json(), encoding="utf-8")
    return build(service_name, version, credentials=credentials, cache_discovery=False)


def check_calendar_availability(
    start: datetime,
    duration_minutes: int,
    timezone_name: str,
) -> bool:
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("Calendar availability checks need a timezone-aware start time.")
    if not 1 <= duration_minutes <= 480:
        raise ValueError("Duration must be between 1 and 480 minutes.")

    service = _google_service("calendar", "v3")
    end = start + timedelta(minutes=duration_minutes)
    calendar_id = _calendar_id()
    result = (
        service.freebusy()
        .query(
            body={
                "timeMin": start.isoformat(),
                "timeMax": end.isoformat(),
                "timeZone": timezone_name,
                "items": [{"id": calendar_id}],
            }
        )
        .execute()
    )
    calendars = result.get("calendars")
    if not isinstance(calendars, dict) or calendar_id not in calendars:
        raise RuntimeError("Google Calendar returned no availability data for the selected calendar.")
    calendar = calendars[calendar_id]
    if not isinstance(calendar, dict):
        raise RuntimeError("Google Calendar returned invalid availability data.")
    if calendar.get("errors"):
        raise RuntimeError(f"Google Calendar availability check failed: {calendar['errors']}")
    busy = calendar.get("busy")
    if not isinstance(busy, list):
        raise RuntimeError("Google Calendar returned no busy-time list.")
    return not busy


def create_calendar_event(draft: dict) -> dict:
    start = datetime.fromisoformat(draft["start"])
    duration = int(draft["duration_minutes"])
    if not check_calendar_availability(start, duration, draft["timezone"]):
        raise CalendarConflictError(
            "This time is no longer available. Check another time and try again."
        )

    checked_draft = build_appointment_draft(
        title=draft["title"],
        start=start,
        duration_minutes=duration,
        attendees=draft["attendees"],
        description=draft["description"],
        timezone_name=draft["timezone"],
        event_id=draft["event_id"],
    )
    service = _google_service("calendar", "v3")
    event = {
        "id": checked_draft["event_id"],
        "summary": checked_draft["title"],
        "description": checked_draft["description"],
        "start": {
            "dateTime": checked_draft["start"],
            "timeZone": checked_draft["timezone"],
        },
        "end": {
            "dateTime": checked_draft["end"],
            "timeZone": checked_draft["timezone"],
        },
    }
    if checked_draft["attendees"]:
        event["attendees"] = [
            {"email": address} for address in checked_draft["attendees"]
        ]

    result = (
        service.events()
        .insert(
            calendarId=_calendar_id(),
            body=event,
            sendUpdates="all" if checked_draft["attendees"] else "none",
        )
        .execute()
    )
    if not isinstance(result, dict) or result.get("id") != checked_draft["event_id"]:
        raise RuntimeError("Google Calendar did not confirm the created event.")
    return result


def send_email(draft: dict) -> str:
    recipients = draft.get("recipients")
    if not isinstance(recipients, list) or not recipients:
        raise ValueError("Email must have at least one recipient.")
    if any(not isinstance(address, str) for address in recipients):
        raise ValueError("Email has an invalid recipient address.")
    recipients = validate_email_recipients(", ".join(recipients))

    subject = draft.get("subject", "")
    body = draft.get("body", "")
    if not isinstance(subject, str):
        raise ValueError("Email has an invalid subject.")
    subject = validate_email_subject(subject)
    if not isinstance(body, str) or not body.strip() or len(body) > 2500:
        raise ValueError("Email body must contain 1 to 2,500 characters.")

    message = EmailMessage()
    message["To"] = ", ".join(recipients)
    message["Subject"] = subject
    message.set_content(body)
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
    result = (
        _google_service("gmail", "v1")
        .users()
        .messages()
        .send(userId="me", body={"raw": raw})
        .execute()
    )
    message_id = result.get("id")
    if not isinstance(message_id, str) or not _MESSAGE_ID_PATTERN.fullmatch(message_id):
        raise RuntimeError("Google returned an invalid message ID after sending.")
    return message_id
