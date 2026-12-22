import json
import os
import unittest
from unittest.mock import Mock, patch

import requests

from core.llm_client import _post_with_rate_limit_retries
from core.llm_client import generate_text


def _response(status_code, body, headers=None):
    response = requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    response._content = json.dumps(body).encode("utf-8")
    return response


class RateLimitRetryTests(unittest.TestCase):
    @patch("core.llm_client.time.sleep")
    @patch("core.llm_client.requests.post")
    def test_retries_429_using_retry_after(self, post, sleep):
        post.side_effect = [
            _response(429, {"error": {"code": "rate_limit_exceeded"}}, {"Retry-After": "0"}),
            _response(200, {"choices": []}),
        ]

        result = _post_with_rate_limit_retries(
            "https://api.openai.com/v1/chat/completions",
            provider="OpenAI",
            headers={},
            payload={},
            timeout=10,
        )

        self.assertEqual(result.status_code, 200)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(0.0)

    @patch("core.llm_client.time.sleep")
    @patch("core.llm_client.requests.post")
    def test_does_not_retry_exhausted_quota(self, post, sleep):
        post.return_value = _response(429, {"error": {"code": "insufficient_quota"}})

        with self.assertRaisesRegex(RuntimeError, "billing and usage limits"):
            _post_with_rate_limit_retries(
                "https://api.openai.com/v1/chat/completions",
                provider="OpenAI",
                headers={},
                payload={},
                timeout=10,
            )

        post.assert_called_once()
        sleep.assert_not_called()

    @patch("core.llm_client.time.sleep")
    @patch("core.llm_client.requests.post")
    def test_reports_persistent_rate_limit_after_bounded_retries(self, post, sleep):
        post.return_value = _response(429, {"error": {"code": "rate_limit_exceeded"}})

        with self.assertRaisesRegex(RuntimeError, "persisted after 4 attempts"):
            _post_with_rate_limit_retries(
                "https://api.openai.com/v1/chat/completions",
                provider="OpenAI",
                headers={},
                payload={},
                timeout=10,
            )

        self.assertEqual(post.call_count, 4)
        self.assertEqual(sleep.call_count, 3)


class OllamaGenerationTests(unittest.TestCase):
    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen3.5:4b"})
    @patch("core.llm_client.requests.post")
    def test_disables_thinking_and_limits_generated_tokens(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": "Generated answer"}}
        post.return_value = response

        result = generate_text("prompt")

        self.assertEqual(result, "Generated answer")
        payload = post.call_args.kwargs["json"]
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["options"]["num_predict"], 512)

    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen3.5:4b"})
    @patch("core.llm_client.requests.post")
    def test_includes_ollama_error_body_for_server_errors(self, post):
        response = Mock()
        response.ok = False
        response.status_code = 500
        response.json.return_value = {"error": "model runner exited unexpectedly"}
        post.return_value = response

        with self.assertRaisesRegex(
            RuntimeError,
            "Ollama model 'qwen3.5:4b' returned HTTP 500: model runner exited unexpectedly",
        ):
            generate_text("prompt")

    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen3.5:4b"})
    @patch("core.llm_client.requests.post", side_effect=requests.exceptions.ReadTimeout)
    def test_reports_ollama_read_timeout_with_model_guidance(self, post):
        with self.assertRaisesRegex(TimeoutError, "qwen3.5:4b.*faster local model"):
            generate_text("prompt")

        post.assert_called_once()


class ProviderOverrideTests(unittest.TestCase):
    @patch.dict(
        os.environ,
        {"LLM_PROVIDER": "ollama", "GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-model"},
    )
    @patch("core.llm_client.requests.post")
    def test_groq_override_does_not_change_default_provider(self, post):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Hosted answer"}}]}
        post.return_value = response

        result = generate_text("prompt", provider_override="groq")

        self.assertEqual(result, "Hosted answer")
        self.assertEqual(post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(os.getenv("LLM_PROVIDER"), "ollama")


if __name__ == "__main__":
    unittest.main()
