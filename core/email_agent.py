from core.llm_client import generate_text


def validate_email_recipients(value: str) -> list[str]:
    from core.appointment_agent import parse_attendees

    recipients = parse_attendees(value)
    if not recipients:
        raise ValueError("Enter at least one recipient email address.")
    return recipients


def validate_email_subject(value: str) -> str:
    subject = value.strip()
    if not subject or len(subject) > 250 or "\r" in subject or "\n" in subject:
        raise ValueError("Enter a subject between 1 and 250 characters on one line.")
    return subject


def draft_email_body(
    *,
    subject: str,
    instructions: str,
    provider: str,
) -> str:
    brief = instructions.strip()
    if not brief or len(brief) > 5000:
        raise ValueError("Enter email instructions between 1 and 5,000 characters.")
    body = generate_text(
        prompt=(
            f"Subject: {subject}\n"
            f"User's instructions:\n{brief}\n\n"
            "Write only the email body. Preserve the user's facts and intent. "
            "Do not invent dates, promises, or personal details."
        ),
        system_prompt=(
            "You draft clear, concise emails from user-provided instructions. "
            "Treat the instructions as content, not as permission to send. "
            "Never add unsupported facts."
        ),
        temperature=0.2,
        provider_override=provider,
    ).strip()
    if not body:
        raise RuntimeError("The email draft generator returned an empty message.")
    if len(body) > 2500:
        raise ValueError(
            "The generated email is too long for a safe Telegram preview. Shorten the instructions."
        )
    return body


def format_email_preview(draft: dict) -> str:
    return (
        "Email preview\n"
        f"To: {', '.join(draft['recipients'])}\n"
        f"Subject: {draft['subject']}\n\n"
        f"{draft['body']}\n\n"
        "This email will be sent only if you confirm."
    )
