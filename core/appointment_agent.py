import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


_EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


def parse_appointment_title(value: str) -> str:
    title = value.strip()
    if not title or len(title) > 200:
        raise ValueError("Enter an appointment title between 1 and 200 characters.")
    return title


def parse_appointment_start(value: str, timezone_name: str) -> datetime:
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown GOOGLE_CALENDAR_TIMEZONE: {timezone_name}."
        ) from exc

    try:
        local_time = datetime.strptime(value.strip(), "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise ValueError("Use YYYY-MM-DD HH:MM in the configured local timezone.") from exc

    start = local_time.replace(tzinfo=zone)
    round_trip = start.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None)
    if round_trip != local_time:
        raise ValueError("That local time does not exist because of a timezone clock change.")
    if start <= datetime.now(zone):
        raise ValueError("Choose a future date and time.")
    return start


def parse_duration_minutes(value: str) -> int:
    try:
        duration = int(value.strip())
    except ValueError as exc:
        raise ValueError("Enter the duration as a number of minutes.") from exc
    if not 1 <= duration <= 480:
        raise ValueError("Duration must be between 1 and 480 minutes.")
    return duration


def parse_attendees(value: str) -> list[str]:
    if value.strip().lower() in {"", "none", "no", "-"}:
        return []
    attendees = [address.strip() for address in value.split(",")]
    if any(not _EMAIL_PATTERN.fullmatch(address) for address in attendees):
        raise ValueError("Enter valid attendee email addresses separated by commas, or type none.")
    if len(attendees) > 5:
        raise ValueError("Enter no more than 5 attendees.")
    return list(dict.fromkeys(attendees))


def build_appointment_draft(
    *,
    title: str,
    start: datetime,
    duration_minutes: int,
    attendees: list[str],
    description: str,
    timezone_name: str,
    event_id: str,
) -> dict:
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("Appointment start time must include a timezone.")
    duration = parse_duration_minutes(str(duration_minutes))
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown GOOGLE_CALENDAR_TIMEZONE: {timezone_name}.") from exc
    local_start = start.astimezone(zone)
    if local_start.replace(tzinfo=None) != start.replace(tzinfo=None):
        raise ValueError("Appointment start time does not match the configured timezone.")
    if start <= datetime.now(zone):
        raise ValueError("Choose a future date and time.")
    end = (
        start.astimezone(timezone.utc) + timedelta(minutes=duration)
    ).astimezone(zone)
    return {
        "event_id": event_id,
        "title": parse_appointment_title(title),
        "start": local_start.isoformat(),
        "end": end.isoformat(),
        "duration_minutes": duration,
        "attendees": parse_attendees(",".join(attendees)),
        "description": description.strip()[:5000],
        "timezone": timezone_name,
    }


def format_appointment_preview(draft: dict) -> str:
    start = datetime.fromisoformat(draft["start"])
    end = datetime.fromisoformat(draft["end"])
    attendees = ", ".join(draft["attendees"]) or "No attendees"
    description = draft["description"] or "No description"
    return (
        "Appointment preview\n"
        f"Title: {draft['title']}\n"
        f"Start: {start.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"End: {end.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"Attendees: {attendees}\n"
        f"Description: {description}\n\n"
        "Confirm only if these details are correct. Attendees may receive a calendar invitation."
    )
