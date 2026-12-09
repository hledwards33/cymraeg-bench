import http.server
import json
import os
import threading
import unittest
from unittest.mock import patch

from aisteddfod_benchmarks.config import ModelConfig
from aisteddfod_benchmarks import providers


def model(provider: str, **kwargs) -> ModelConfig:
    return ModelConfig(
        "m", "M", provider, "api-model", "KEY", "https://example.test/v1",
        input_usd_per_million=1, output_usd_per_million=2,
        **kwargs,
    )


class ProviderTests(unittest.TestCase):
    def tearDown(self):
        providers.close_connections()

    def test_post_json_sends_user_agent_on_every_attempt(self):
        headers = {"Authorization": "Bearer test", "Content-Type": "application/json"}
        payload = {"message": "Cymraeg: ŵ"}
        with (
            patch.object(providers, "_send_pooled", side_effect=[
                TimeoutError("retry"), (200, {}, b'{"ok": true}')
            ]) as send,
            patch.object(providers.time, "sleep"),
        ):
            response, _ = providers._post_json(
                "https://example.test/v1/chat/completions", headers, payload,
                attempts=2, timeout=7,
            )
        self.assertEqual(response, {"ok": True})
        self.assertEqual(send.call_count, 2)
        for call in send.call_args_list:
            url, sent_headers, body, timeout = call.args
            self.assertEqual(url, "https://example.test/v1/chat/completions")
            self.assertEqual(
                sent_headers["User-Agent"],
                "cymraeg-bench (+https://github.com/BangorAI/cymraeg-bench)",
            )
            self.assertEqual(sent_headers["Authorization"], "Bearer test")
            self.assertEqual(sent_headers["Content-Type"], "application/json")
            self.assertEqual(sent_headers["Connection"], "keep-alive")
            self.assertEqual(json.loads(body), payload)
            self.assertEqual(timeout, 7)
        self.assertEqual(headers, {
            "Authorization": "Bearer test", "Content-Type": "application/json"
        })

    def test_post_json_preserves_explicit_user_agent_case_insensitively(self):
        for name in ("User-Agent", "user-agent", "USER-AGENT"):
            with self.subTest(name=name):
                headers = {name: "custom-client/1.0"}
                with patch.object(providers, "_send_pooled",
                                  return_value=(200, {}, b"{}")) as send:
                    providers._post_json("https://example.test", headers, {})
                sent_headers = send.call_args.args[1]
                self.assertEqual(sent_headers[name], "custom-client/1.0")
                self.assertEqual(
                    sum(k.lower() == "user-agent" for k in sent_headers), 1
                )
                self.assertEqual(headers, {name: "custom-client/1.0"})

    def test_post_json_reuses_keep_alive_connection(self):
        client_addrs: list[tuple[str, int]] = []

        class KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                client_addrs.append(self.client_address)
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), KeepAliveHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            with patch.object(providers.urllib.request, "getproxies", return_value={}):
                for i in range(3):
                    resp, _ = providers._post_json(
                        url, {"Content-Type": "application/json"}, {"i": i}
                    )
                    self.assertEqual(resp, {"ok": True})
        finally:
            providers.close_connections()
            server.shutdown()
            server.server_close()

        self.assertEqual(len(client_addrs), 3)
        self.assertEqual(len(set(client_addrs)), 1)

    def test_post_json_recovers_from_stale_keep_alive_connection(self):
        calls = 0

        class DropAfterFirstHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                nonlocal calls
                calls += 1
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({"call": calls}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                if calls == 1:
                    self.close_connection = True

            def log_message(self, format, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), DropAfterFirstHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            with patch.object(providers.urllib.request, "getproxies", return_value={}):
                first, _ = providers._post_json(url, {"Content-Type": "application/json"}, {"n": 1})
                second, _ = providers._post_json(url, {"Content-Type": "application/json"}, {"n": 2})
        finally:
            providers.close_connections()
            server.shutdown()
            server.server_close()

        self.assertEqual(first, {"call": 1})
        self.assertEqual(second, {"call": 2})

    def test_openrouter_response_and_cost(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertEqual(headers["Authorization"], "Bearer secret")
            self.assertEqual(payload["seed"], 1)
            return {
                "model": "upstream/model",
                "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.001},
            }, 42

        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(model("openrouter"), "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")
        self.assertEqual(response.model, "upstream/model")
        self.assertEqual(response.cost_usd, 0.001)

    def test_openai_extracts_output_blocks(self):
        fake = (
            {
                "model": "api-model", "status": "completed",
                "output": [{"content": [{"type": "output_text", "text": "Y"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
            9,
        )
        def fake_post(url, headers, payload, **kwargs):
            self.assertEqual(payload["max_output_tokens"], 16)
            return fake

        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(model("openai"), "s", "u", max_tokens=8)
        self.assertEqual(response.text, "Y")
        self.assertEqual(response.cost_usd, 0.000004)

    def test_anthropic_omits_deprecated_temperature(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertNotIn("temperature", payload)
            self.assertEqual(payload["max_tokens"], 8)
            return {
                "model": "api-model",
                "content": [{"type": "text", "text": "A"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
                "stop_reason": "end_turn",
            }, 7

        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(model("anthropic"), "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")

    def test_anthropic_controls_effort_and_minimum_output_budget(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertEqual(payload["max_tokens"], 256)
            self.assertEqual(payload["output_config"], {"effort": "low"})
            return {
                "model": "api-model",
                "content": [{"type": "text", "text": "A"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
                "stop_reason": "end_turn",
            }, 7

        configured = model(
            "anthropic", reasoning_effort="low", min_output_tokens=256
        )
        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(configured, "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")

    def test_openrouter_can_disable_reasoning(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertEqual(
                payload["reasoning"], {"effort": "none", "exclude": True}
            )
            return {
                "model": "upstream/model",
                "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }, 4

        configured = model("openrouter", reasoning_effort="none")
        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(configured, "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")

    def test_chat_omits_seed_for_models_without_seed_support(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertNotIn("seed", payload)
            return {
                "model": "upstream/model",
                "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }, 4

        configured = model("openrouter", supports_seed=False)
        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", fake_post):
            response = providers.generate(configured, "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")

    def test_chat_passes_model_repetition_penalty(self):
        def fake_post(url, headers, payload, **kwargs):
            self.assertEqual(payload["repetition_penalty"], 1.15)
            return {
                "model": "api-model",
                "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }, 4

        configured = model("openai_compatible", repetition_penalty=1.15)
        with patch.object(providers, "_post_json", fake_post):
            response = providers.generate(configured, "s", "u", max_tokens=8)
        self.assertEqual(response.text, "A")

    def test_truncated_response_is_an_error(self):
        fake = (
            {
                "model": "upstream/model",
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 8},
            },
            4,
        )
        with patch.dict(os.environ, {"KEY": "secret"}), patch.object(providers, "_post_json", return_value=fake):
            with self.assertRaises(providers.ProviderError):
                providers.generate(model("openrouter"), "s", "u", max_tokens=8)


if __name__ == "__main__":
    unittest.main()
