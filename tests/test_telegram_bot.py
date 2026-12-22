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

        with patch.object(
            telegram_bot.asyncio,
            "to_thread",
            new=AsyncMock(side_effect=RuntimeError("test failure")),
        ), self.assertLogs(telegram_bot.logger, level="ERROR"):
            await telegram_bot.handle_message(update, context)

        message.reply_text.assert_awaited_once_with(
            "Sorry, I couldn't process your question. Check the bot console for details."
        )


if __name__ == "__main__":
    unittest.main()
