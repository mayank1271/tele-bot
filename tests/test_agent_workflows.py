import base64
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from core.appointment_agent import (
    build_appointment_draft,
    parse_appointment_start,
    parse_attendees,
    parse_duration_minutes,
)
from core.email_agent import draft_email_body, validate_email_recipients
from core.google_workspace import (
    CalendarConflictError,
    check_calendar_availability,
    create_calendar_event,
    send_email,
)


class AppointmentWorkflowTests(unittest.TestCase):
    def test_parses_future_local_time_and_rejects_invalid_times(self):
        future = (datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=2)).replace(
            second=0, microsecond=0
        )
        parsed = parse_appointment_start(
            future.strftime("%Y-%m-%d %H:%M"),
            "Asia/Kolkata",
        )

        self.assertEqual(parsed.tzinfo, ZoneInfo("Asia/Kolkata"))
        with self.assertRaisesRegex(ValueError, "Use YYYY-MM-DD HH:MM"):
            parse_appointment_start("tomorrow morning", "Asia/Kolkata")

    def test_validates_duration_and_attendees(self):
        self.assertEqual(parse_duration_minutes("45"), 45)
        with self.assertRaisesRegex(ValueError, "between 1 and 480"):
            parse_duration_minutes("0")
        with self.assertRaisesRegex(ValueError, "valid attendee"):
            parse_attendees("not-an-email")
        with self.assertRaisesRegex(ValueError, "no more than 5"):
            parse_attendees(",".join(f"user{i}@example.com" for i in range(6)))

    @patch("core.google_workspace.check_calendar_availability", return_value=False)
    @patch("core.google_workspace._google_service")
    def test_calendar_conflict_prevents_event_insert(self, service, availability):
        start = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=2)
        draft = build_appointment_draft(
            title="Project review",
            start=start,
            duration_minutes=30,
            attendees=[],
            description="Review milestones",
            timezone_name="Asia/Kolkata",
            event_id="a" * 32,
        )

        with self.assertRaises(CalendarConflictError):
            create_calendar_event(draft)

        availability.assert_called_once()
        service.assert_not_called()

    @patch("core.google_workspace.check_calendar_availability", return_value=True)
    @patch("core.google_workspace._google_service")
    def test_confirmation_creates_event_and_requests_attendee_updates(
        self, get_service, availability
    ):
        start = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=2)
        draft = build_appointment_draft(
            title="Project review",
            start=start,
            duration_minutes=30,
            attendees=["person@example.com"],
            description="Review milestones",
            timezone_name="Asia/Kolkata",
            event_id="a" * 32,
        )
        insert = get_service.return_value.events.return_value.insert
        insert.return_value.execute.return_value = {"id": draft["event_id"]}

        result = create_calendar_event(draft)

        self.assertEqual(result["id"], draft["event_id"])
        availability.assert_called_once()
        get_service.assert_called_once_with("calendar", "v3")
        self.assertEqual(insert.call_args.kwargs["sendUpdates"], "all")

    @patch("core.google_workspace._google_service")
    def test_missing_calendar_availability_is_an_error(self, get_service):
        query = get_service.return_value.freebusy.return_value.query
        query.return_value.execute.return_value = {"calendars": {}}
        start = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=2)

        with self.assertRaisesRegex(RuntimeError, "no availability data"):
            check_calendar_availability(start, 30, "Asia/Kolkata")


class EmailWorkflowTests(unittest.TestCase):
    def test_email_draft_uses_selected_provider_and_user_brief(self):
        with patch(
            "core.email_agent.generate_text",
            return_value="Hello,\nThe meeting is confirmed.",
        ) as generate:
            body = draft_email_body(
                subject="Meeting",
                instructions="Confirm our meeting for next week.",
                provider="groq",
            )

        self.assertIn("meeting is confirmed", body)
        self.assertEqual(generate.call_args.kwargs["provider_override"], "groq")
        self.assertIn("Confirm our meeting", generate.call_args.kwargs["prompt"])

    @patch("core.google_workspace._google_service")
    def test_email_is_sent_as_mime_content(self, get_service):
        send = Mock()
        send.execute.return_value = {"id": "google-message-id"}
        messages = Mock(send=Mock(return_value=send))
        users = Mock(messages=Mock(return_value=messages))
        service = Mock(users=Mock(return_value=users))
        get_service.return_value = service

        message_id = send_email(
            {
                "recipients": ["person@example.com"],
                "subject": "Meeting",
                "body": "Hello from the assistant.",
            }
        )

        self.assertEqual(message_id, "google-message-id")
        get_service.assert_called_once_with("gmail", "v1")
        raw = messages.send.call_args.kwargs["body"]["raw"]
        decoded = base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8")
        self.assertIn("To: person@example.com", decoded)
        self.assertIn("Subject: Meeting", decoded)
        self.assertIn("Hello from the assistant.", decoded)

    def test_rejects_invalid_recipient_and_empty_recipients(self):
        with self.assertRaisesRegex(ValueError, "valid attendee"):
            validate_email_recipients("not-an-email")
        with self.assertRaisesRegex(ValueError, "at least one recipient"):
            validate_email_recipients("none")


if __name__ == "__main__":
    unittest.main()
