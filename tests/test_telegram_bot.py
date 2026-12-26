import unittest
import os
from unittest.mock import AsyncMock, Mock, patch

with patch("dotenv.load_dotenv"), patch("core.vector_store.ChromaRAGStore"):
    import telegram_bot


class TelegramBotTests(unittest.IsolatedAsyncioTestCase):
    def test_empty_index_does_not_call_the_model(self):
        with patch.object(telegram_bot.store, "query", return_value=[]), patch.object(
            telegram_bot, "generate_text"
        ) as generate:
            answer = telegram_bot._answer_question("What is in the document?")

        self.assertIn("Upload and index a document", answer)
        generate.assert_not_called()

    @patch.dict(
        os.environ,
        {"LLM_PROVIDER": "ollama", "TELEGRAM_LLM_PROVIDER": "groq"},
    )
    def test_uses_telegram_provider_without_changing_global_provider(self):
        matches = [
            {
                "metadata": {"source": "guide.pdf", "page": 3},
                "text": "The library opens at 9 AM.",
            }
        ]
        with patch.object(
            telegram_bot.store, "query", return_value=matches
        ) as query, patch.object(
            telegram_bot, "generate_text", return_value="Answer"
        ) as generate:
            answer = telegram_bot._answer_question("When does the library open?")

        self.assertEqual(answer, "Answer")
        query.assert_called_once_with("When does the library open?", top_k=4)
        self.assertEqual(generate.call_args.kwargs["provider_override"], "groq")
        self.assertIn("The library opens at 9 AM.", generate.call_args.kwargs["prompt"])
        self.assertIn("Source: guide.pdf | Page: 3", generate.call_args.kwargs["prompt"])
        self.assertIn("only from the provided retrieved excerpts", generate.call_args.kwargs["system_prompt"])
        self.assertEqual(os.getenv("LLM_PROVIDER"), "ollama")

    async def test_message_work_runs_in_a_worker_thread(self):
        message = Mock(text="Question about my documents")
        message.reply_text = AsyncMock()
        update = Mock(effective_message=message)
        context = Mock()
        context.user_data = {}

        with patch.object(
            telegram_bot.asyncio,
            "to_thread",
            new=AsyncMock(return_value="Answer"),
        ) as to_thread:
            await telegram_bot.handle_message(update, context)

        to_thread.assert_awaited_once_with(
            telegram_bot._answer_question, "Question about my documents"
        )
        message.reply_text.assert_awaited_once_with("Answer")

    async def test_processing_errors_are_logged_and_reported(self):
        message = Mock(text="Question")
        message.reply_text = AsyncMock()
        update = Mock(effective_message=message)
        context = Mock()
        context.user_data = {}

        with patch.object(
            telegram_bot.asyncio,
            "to_thread",
            new=AsyncMock(side_effect=RuntimeError("test failure")),
        ), self.assertLogs(telegram_bot.logger, level="ERROR"):
            await telegram_bot.handle_message(update, context)

        message.reply_text.assert_awaited_once_with(
            "Sorry, I couldn't process your question. Check the bot console for details."
        )

    @patch.dict(os.environ, {"TELEGRAM_ALLOWED_USER_IDS": "123"})
    async def test_natural_language_appointment_request_starts_specialist_workflow(self):
        message = Mock(text="Please schedule a meeting")
        message.reply_text = AsyncMock()
        update = Mock(effective_message=message, effective_user=Mock(id=123))
        context = Mock()
        context.user_data = {}

        with patch.object(
            telegram_bot, "_start_workflow", new=AsyncMock()
        ) as start_workflow:
            await telegram_bot.handle_message(update, context)

        start_workflow.assert_awaited_once_with(update, context, "appointment")

    def test_question_about_writing_email_is_not_routed_to_send_workflow(self):
        self.assertFalse(telegram_bot._is_action_request("How do I write an email?", "email"))
        self.assertTrue(telegram_bot._is_action_request("Could you write an email?", "email"))

    @patch.dict(os.environ, {"TELEGRAM_ALLOWED_USER_IDS": "123"})
    async def test_confirmation_runs_email_action_only_after_confirm(self):
        draft = {
            "recipients": ["person@example.com"],
            "subject": "Meeting follow-up",
            "body": "Thanks for meeting.",
        }
        context = Mock()
        context.user_data = {
            "pending_action": {
                "token": "abcdef123456",
                "kind": "email",
                "draft": draft,
                "status": "pending",
            }
        }
        query = Mock(
            data="confirm:abcdef123456",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = Mock(callback_query=query, effective_user=Mock(id=123))

        with patch.object(
            telegram_bot.asyncio,
            "to_thread",
            new=AsyncMock(return_value="google-message-id"),
        ) as to_thread:
            await telegram_bot.handle_confirmation(update, context)

        to_thread.assert_awaited_once_with(telegram_bot.send_email, draft)
        self.assertNotIn("pending_action", context.user_data)
        query.edit_message_text.assert_awaited_with(
            "Email sent. Google message ID: google-message-id"
        )

    @patch.dict(os.environ, {"TELEGRAM_ALLOWED_USER_IDS": "123"})
    async def test_cancel_confirmation_never_calls_google(self):
        context = Mock()
        context.user_data = {
            "pending_action": {
                "token": "abcdef123456",
                "kind": "email",
                "draft": {},
                "status": "pending",
            }
        }
        query = Mock(
            data="cancel:abcdef123456",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = Mock(callback_query=query, effective_user=Mock(id=123))

        with patch.object(telegram_bot.asyncio, "to_thread", new=AsyncMock()) as to_thread:
            await telegram_bot.handle_confirmation(update, context)

        to_thread.assert_not_awaited()
        self.assertNotIn("pending_action", context.user_data)
        query.edit_message_text.assert_awaited_once_with(
            "Canceled. No external action was taken."
        )

    @patch.dict(os.environ, {"TELEGRAM_ALLOWED_USER_IDS": "123"})
    async def test_processing_action_cannot_be_canceled_or_repeated(self):
        pending = {
            "token": "abcdef123456",
            "kind": "email",
            "draft": {},
            "status": "processing",
        }
        context = Mock()
        context.user_data = {"pending_action": pending}
        query = Mock(
            data="cancel:abcdef123456",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = Mock(callback_query=query, effective_user=Mock(id=123))

        with patch.object(telegram_bot.asyncio, "to_thread", new=AsyncMock()) as to_thread:
            await telegram_bot.handle_confirmation(update, context)

        to_thread.assert_not_awaited()
        self.assertIs(context.user_data["pending_action"], pending)
        query.edit_message_text.assert_not_awaited()

    @patch.dict(os.environ, {"TELEGRAM_ALLOWED_USER_IDS": ""})
    async def test_actions_are_disabled_when_allow_list_is_empty(self):
        message = Mock(text="Please send an email")
        message.reply_text = AsyncMock()
        update = Mock(effective_message=message, effective_user=Mock(id=123))
        context = Mock()
        context.user_data = {}

        with patch.object(
            telegram_bot, "_start_workflow", new=AsyncMock()
        ) as start_workflow:
            await telegram_bot.handle_message(update, context)

        start_workflow.assert_not_awaited()
        message.reply_text.assert_awaited_once()
        self.assertIn("actions are disabled", message.reply_text.await_args.args[0])


if __name__ == "__main__":
    unittest.main()
