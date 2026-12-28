import urllib.error
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.common import model_client, runner
from src.mmlu_pro.controller import variant


class ModelClientTests(unittest.TestCase):
    def test_cloudflare_config_uses_defaults_and_requires_credentials(self):
        config = model_client.get_model_config({
            "CLOUDFLARE_ACCOUNT_ID": " account ",
            "CLOUDFLARE_API_TOKEN": " token ",
            "CLOUDFLARE_MODEL": " ",
        })
        self.assertEqual(config["account_id"], "account")
        self.assertEqual(config["api_token"], "token")
        self.assertEqual(config["model"], "@cf/meta/llama-3.1-8b-instruct-fp8-fast")
        with self.assertRaisesRegex(RuntimeError, "CLOUDFLARE_ACCOUNT_ID"):
            model_client.get_model_config({"CLOUDFLARE_API_TOKEN": "token"})

    def test_cloudflare_request_uses_timeout_and_retries_rate_limit(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices": []}'
        rate_limit = urllib.error.HTTPError(
            "https://example.test", 429, "rate limited", {}, None
        )
        rate_limit.read = Mock(return_value=b'{"error":"busy"}')
        with (
            patch.object(model_client.urllib.request, "urlopen", side_effect=[rate_limit, response]) as urlopen,
            patch.object(model_client.time, "sleep") as sleep,
        ):
            client = model_client.get_client(
                max_retries=1,
                timeout=4.5,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            client.create_completion({"model": "model"})
        self.assertEqual(urlopen.call_args_list[0].kwargs["timeout"], 4.5)
        self.assertEqual(urlopen.call_args_list[1].kwargs["timeout"], 4.5)
        sleep.assert_called_once_with(0.25)

    def test_cloudflare_retries_transient_network_and_server_errors(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"choices": []}'
        server_error = urllib.error.HTTPError(
            "https://example.test", 503, "unavailable", {}, None
        )
        server_error.read = Mock(return_value=b"maintenance")
        with (
            patch.object(model_client.urllib.request, "urlopen", side_effect=[TimeoutError("temporary"), server_error, response]) as urlopen,
            patch.object(model_client.time, "sleep"),
        ):
            client = model_client.get_client(
                max_retries=2,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            client.create_completion({"model": "model"})
        self.assertEqual(urlopen.call_count, 3)

    def test_cloudflare_does_not_retry_non_retryable_http_errors(self):
        unauthorized = urllib.error.HTTPError(
            "https://example.test", 401, "unauthorized", {}, None
        )
        unauthorized.read = Mock(return_value=b"invalid credentials")
        with (
            patch.object(model_client.urllib.request, "urlopen", side_effect=unauthorized) as urlopen,
            patch.object(model_client.time, "sleep") as sleep,
        ):
            client = model_client.get_client(
                max_retries=3,
                environ={"CLOUDFLARE_ACCOUNT_ID": "account", "CLOUDFLARE_API_TOKEN": "token"},
            )
            with self.assertRaisesRegex(model_client.CloudflareAPIError, "HTTP 401.*invalid credentials") as raised:
                client.create_completion({"model": "model"})
        self.assertEqual(raised.exception.status_code, 401)
        urlopen.assert_called_once()
        sleep.assert_not_called()

    def test_active_model_callers_use_the_shared_cloudflare_model(self):
        environ = {
            "CLOUDFLARE_ACCOUNT_ID": "account",
            "CLOUDFLARE_API_TOKEN": "token",
            "CLOUDFLARE_MODEL": "@cf/meta/llama-3.1-8b-instruct-fp8-fast",
        }
        config = model_client.get_model_config(environ)
        self.assertEqual(config["provider"], "cloudflare")
        self.assertEqual(config["model"], "@cf/meta/llama-3.1-8b-instruct-fp8-fast")

        fake_response = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content="#### 2"),
        )])
        observed = []

        class FakeCompletions:
            def create(self, **kwargs):
                observed.append(kwargs["model"])
                return fake_response

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with (
            patch.object(model_client, "get_model_config", return_value=config),
            patch.object(model_client, "get_client", return_value=fake_client),
        ):
            runner.get_prediction("question", "harness")
            variant.get_model()
        self.assertEqual(set(observed), {"@cf/meta/llama-3.1-8b-instruct-fp8-fast"})
