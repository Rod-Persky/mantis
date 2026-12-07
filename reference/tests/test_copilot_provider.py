# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import asynccontextmanager
import asyncio
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import litellm

from core import copilot_provider as provider
from core.config import get_llm_kwargs


def event(kind, **data):
    return NS(type=kind, data=NS(**data))


class FakeSession:
    def __init__(self, options, *, mode="tool"):
        self.options = options
        self.mode = mode
        self.closed = False
        self.aborted = False
        self.started = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.disconnect()

    async def disconnect(self):
        self.closed = True
        if self.mode == "cleanup_error":
            raise RuntimeError("synthetic disconnect failure")

    async def get_events(self):
        return [event("session.start", selected_model="test")]

    def on(self, callback):
        self.callback = callback

    async def abort(self):
        self.aborted = True
        if self.mode == "abort_error":
            raise RuntimeError("synthetic abort failure")
        if self.mode == "abort_hang":
            await asyncio.Future()

    async def send_and_wait(self, prompt, **kwargs):
        self.started.set()
        self.prompt = json.loads(prompt)
        self.callback(event("assistant.turn_start"))
        if self.mode == "zero_usage_error":
            raise RuntimeError("failed before usage reporting")
        usage = event(
            "assistant.usage", input_tokens=100, output_tokens=20,
            cache_read_tokens=30, reasoning_tokens=4, model=self.options.get("model", "test"),
        )
        if self.mode == "duplicate_events":
            usage.id = "usage-event"
        self.callback(usage)
        if self.mode == "duplicate_events":
            self.callback(usage)
            self.callback(usage)
        if self.mode == "multiple_turns":
            self.callback(event("assistant.turn_start"))
            self.callback(event(
                "assistant.usage", input_tokens=50, output_tokens=10,
                cache_read_tokens=10, reasoning_tokens=2, model="test",
            ))
        if self.mode in ("timeout", "abort_error", "abort_hang"):
            raise TimeoutError("test")
        if self.mode == "cancel":
            self.callback(event("assistant.message_delta", delta_content="partial"))
            await asyncio.Future()
        if self.mode == "value_error":
            raise ValueError("synthetic SDK validation failure")
        if self.mode == "rpc_error":
            raise provider.CopilotError(400, "synthetic RPC failure")
        if self.mode == "error":
            self.callback(event("session.error", error_type="test_error", message="failed"))
            return None
        if self.mode == "rate_limit":
            self.callback(event("session.error", error_type="rate_limited", message="Try later.", status_code=429))
            return None
        if self.mode in ("text", "prefix", "mismatch"):
            delta = '{"answer":42}' if self.mode == "text" else '{"answer":'
            if self.mode == "mismatch":
                delta = "different"
            self.callback(event("assistant.message_delta", delta_content=delta))
            return NS(data=NS(content='{"answer":42}'))
        if self.mode == "tool_text":
            self.callback(event("assistant.message_delta", delta_content="Looking up alpha."))
        for index, tool in enumerate(self.options["tools"]["definitions"]):
            tool.handler(NS(
                tool_name=tool.name, tool_call_id=f"call-{index}",
                arguments={"key": 7 if self.mode == "invalid" else "alpha"},
            ))
        return None


class CopilotProviderTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        catalog = dict(provider._CATALOG)
        default = provider._DEFAULT_MODEL
        self.addCleanup(lambda: (provider._CATALOG.clear(), provider._CATALOG.update(catalog)))
        self.addCleanup(setattr, provider, "_DEFAULT_MODEL", default)
        provider._CATALOG["test"] = {"reasoning_efforts": ["low", "medium", "high"]}
        self.sessions = []
        self.mode = "tool"
        self.real_client = provider._client

        class Client:
            async def list_models(inner):
                return []

            async def create_session(inner, **options):
                session = FakeSession(options, mode=self.mode)
                self.sessions.append(session)
                return session

        @asynccontextmanager
        async def client():
            yield Client(), "/synthetic-sdk-state"

        self.client_patch = mock.patch.object(provider, "_client", client)
        self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.messages = [
            {"role": "system", "content": "Only ADK executes operations."},
            {"role": "user", "content": "Look up alpha."},
        ]
        self.tools = [{
            "type": "function",
            "function": {
                "name": "lookup", "description": "Synthetic lookup.",
                "parameters": {
                    "type": "object", "properties": {"key": {"type": "string"}},
                    "required": ["key"], "additionalProperties": False,
                },
            },
        }]

    async def test_native_tool_handoff_and_usage(self):
        response = await provider._request("test", self.messages, {"tools": self.tools}, 10)
        call = response.choices[0].message.tool_calls[0]
        self.assertEqual(call.id, "call-0")
        self.assertEqual(json.loads(call.function.arguments), {"key": "alpha"})
        self.assertEqual(response.usage.total_tokens, 120)
        self.assertEqual(response.usage.prompt_tokens_details.cached_tokens, 30)
        session = self.sessions[0]
        self.assertTrue(session.closed)
        self.assertEqual(session.options["execution"], {"max_tool_turns": 1})
        self.assertFalse(session.options["enable_config_discovery"])
        self.assertFalse(session.options["state"]["infinite_sessions"]["enabled"])
        self.assertTrue(session.options["tools"]["definitions"][0].is_terminal)
        self.assertEqual(session.prompt["messages"], self.messages[1:])

    async def test_parallel_tool_ids_are_preserved(self):
        second = {"type": "function", "function": {**self.tools[0]["function"], "name": "other"}}
        response = await provider._request("test", self.messages, {"tools": [*self.tools, second]}, 10)
        self.assertEqual([call.id for call in response.choices[0].message.tool_calls], ["call-0", "call-1"])

    async def test_invalid_arguments_and_sdk_errors_fail_closed(self):
        for mode in ("invalid", "error"):
            self.mode = mode
            with self.subTest(mode=mode), self.assertRaises(provider.CustomLLMError):
                await provider._request("test", self.messages, {"tools": self.tools}, 10)

    async def test_rate_limit_status_reaches_existing_retry_classifier(self):
        from core.config import is_retryable_llm_error

        provider.register()
        self.mode = "rate_limit"
        with self.assertRaises(litellm.RateLimitError) as raised:
            await litellm.acompletion(model="copilot/test", messages=self.messages)
        self.assertTrue(is_retryable_llm_error(raised.exception))

    async def test_timeout_aborts_before_cleanup(self):
        self.mode = "timeout"
        with self.assertRaises(TimeoutError):
            await provider._request("test", self.messages, {}, 10)
        self.assertTrue(self.sessions[0].aborted)
        self.assertTrue(self.sessions[0].closed)

    async def test_abort_failure_or_hang_preserves_timeout_and_disconnects(self):
        for mode in ("abort_error", "abort_hang"):
            self.mode = mode
            with self.subTest(mode=mode), mock.patch.object(provider, "_CLEANUP_TIMEOUT", 0.01):
                with self.assertRaises(TimeoutError):
                    await provider._request("test", self.messages, {}, 10)
            self.assertTrue(self.sessions[-1].aborted)
            self.assertTrue(self.sessions[-1].closed)

    async def test_cancellation_waits_for_abort_and_disconnect(self):
        self.mode = "cancel"
        task = asyncio.create_task(provider._request("test", self.messages, {}, 10))
        while not self.sessions:
            await asyncio.sleep(0)
        await self.sessions[0].started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(self.sessions[0].aborted)
        self.assertTrue(self.sessions[0].closed)

    async def test_timeout_includes_runtime_startup(self):
        stopped = asyncio.Event()

        @asynccontextmanager
        async def stalled_client():
            try:
                await asyncio.Future()
                yield
            finally:
                stopped.set()

        with mock.patch.object(provider, "_client", stalled_client):
            with self.assertRaises(TimeoutError):
                await provider._request("test", self.messages, {}, 0.01)
        self.assertTrue(stopped.is_set())
        self.assertFalse(self.sessions)

    async def test_cleanup_resists_repeated_cancellation(self):
        started = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def operation():
            started.set()
            await release.wait()
            finished.set()

        task = asyncio.create_task(provider._cleanup(operation()))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(finished.is_set())

    async def test_client_startup_failure_stops_runtime_and_maps_transport_error(self):
        from copilot._jsonrpc import ProcessExitedError

        client = NS(
            start=mock.AsyncMock(side_effect=ProcessExitedError("synthetic transport loss")),
            stop=mock.AsyncMock(),
        )
        with mock.patch("copilot.CopilotClient", return_value=client), mock.patch.object(
            provider, "TemporaryDirectory",
        ) as directory:
            directory.return_value.__enter__.return_value = "/synthetic-sdk-state"
            with self.assertRaises(provider.CopilotError) as raised:
                async with self.real_client():
                    self.fail("Startup failure must not yield a client.")
        self.assertEqual(raised.exception.status_code, 503)
        client.stop.assert_awaited_once()

    async def test_client_cleanup_does_not_replace_authentication_failure(self):
        client = NS(
            start=mock.AsyncMock(),
            get_auth_status=mock.AsyncMock(return_value=NS(is_authenticated=False)),
            stop=mock.AsyncMock(side_effect=RuntimeError("synthetic cleanup failure")),
        )
        with mock.patch("copilot.CopilotClient", return_value=client), mock.patch.object(
            provider, "TemporaryDirectory",
        ) as directory:
            directory.return_value.__enter__.return_value = "/synthetic-sdk-state"
            with self.assertRaises(provider.CopilotError) as raised:
                async with self.real_client():
                    self.fail("Authentication failure must not yield a client.")
        self.assertEqual(raised.exception.status_code, 401)
        client.stop.assert_awaited_once()

    async def test_streams_text_once_with_terminal_usage(self):
        self.mode = "text"
        chunks = [chunk async for chunk in provider.CopilotProvider().astreaming("test", self.messages)]
        self.assertEqual("".join(chunk["text"] for chunk in chunks), '{"answer":42}')
        self.assertEqual(sum(bool(chunk["usage"]) for chunk in chunks), 1)
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 120)

    async def test_stream_appends_any_text_missing_from_deltas(self):
        self.mode = "prefix"
        chunks = [chunk async for chunk in provider.CopilotProvider().astreaming("test", self.messages)]
        self.assertEqual("".join(chunk["text"] for chunk in chunks), '{"answer":42}')
        self.assertEqual(sum(bool(chunk["usage"]) for chunk in chunks), 1)

    async def test_litellm_stream_preserves_complete_parallel_tool_arguments(self):
        provider.register()
        second = {"type": "function", "function": {**self.tools[0]["function"], "name": "other"}}
        stream = await litellm.acompletion(
            model="copilot/test", messages=self.messages, stream=True,
            tools=[*self.tools, second], stream_options={"include_usage": True},
        )
        calls = [
            call
            async for chunk in stream
            for choice in chunk.choices
            for call in choice.delta.tool_calls or []
        ]
        self.assertEqual([call.id for call in calls], ["call-0", "call-1"])
        self.assertEqual([call.function.name for call in calls], ["lookup", "other"])
        self.assertEqual([json.loads(call.function.arguments) for call in calls], [{"key": "alpha"}] * 2)

    async def test_terminal_tool_handoff_preserves_text_when_sdk_has_no_final_message(self):
        self.mode = "tool_text"
        chunks = [chunk async for chunk in provider.CopilotProvider().astreaming(
            "test", self.messages, optional_params={"tools": self.tools},
        )]
        self.assertEqual("".join(chunk["text"] for chunk in chunks), "Looking up alpha.")
        calls = [chunk["tool_use"] for chunk in chunks if chunk.get("tool_use")]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"key": "alpha"})
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 120)

    async def test_litellm_and_adk_use_the_registered_provider(self):
        from google.adk.models.llm_request import LlmRequest
        from google.genai import types
        from core.config import ResilientLiteLlm

        self.mode = "text"
        _, kwargs = get_llm_kwargs("copilot/test", reasoning_effort="low")
        model = ResilientLiteLlm(**kwargs)
        responses = [response async for response in model.generate_content_async(
            LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="Synthetic question.")])]),
        )]
        self.assertEqual(responses[-1].content.parts[0].text, '{"answer":42}')
        self.assertEqual(responses[-1].usage_metadata.total_token_count, 120)

    async def test_litellm_stream_options_and_usage_roundtrip(self):
        self.mode = "text"
        provider.register()
        stream = await litellm.acompletion(
            model="copilot/test", messages=self.messages, stream=True,
            stream_options={"include_usage": True},
        )
        chunks = [chunk async for chunk in stream]
        self.assertEqual("".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices), '{"answer":42}')
        self.assertEqual(sum(chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)), 120)

    async def test_nonreasoning_model_accepts_workflow_hints_but_rejects_explicit_effort(self):
        self.mode = "text"
        provider._CATALOG["test"]["reasoning_efforts"] = []
        _, kwargs = get_llm_kwargs("copilot/test", default_reasoning_effort="medium")
        await litellm.acompletion(messages=self.messages, **kwargs)
        self.assertIsNone(self.sessions[-1].options["inference"]["reasoning_effort"])
        _, kwargs = get_llm_kwargs("copilot/test", reasoning_effort="medium", explicit_reasoning_effort=True)
        with self.assertRaises(litellm.BadRequestError):
            await litellm.acompletion(messages=self.messages, **kwargs)

    async def test_litellm_rejects_unsupported_stream_options_without_retry(self):
        from core.config import is_retryable_llm_error

        provider.register()
        stream = await litellm.acompletion(
            model="copilot/test", messages=self.messages, stream=True,
            temperature=0.25,
        )
        try:
            async for _ in stream:
                self.fail("An invalid request must not emit a chunk.")
        except Exception as exc:
            self.assertFalse(is_retryable_llm_error(exc), str(exc))
        else:
            self.fail("Unsupported options must fail.")

    async def test_sync_completion_inside_event_loop(self):
        self.mode = "text"
        result = provider.CopilotProvider().completion("test", self.messages)
        self.assertEqual(result.choices[0].message.content, '{"answer":42}')

    async def test_unsupported_options_do_not_start_runtime(self):
        for params in ({"max_tokens": 2}, {"tool_choice": "required"}, {"reasoning_effort": "imaginary"}):
            with self.subTest(params=params), self.assertRaises((ValueError, provider.CopilotError)):
                await provider._request("test", self.messages, params, 10)
        self.assertFalse(self.sessions)

    async def test_invalid_options_and_schemas_fail_before_session_creation(self):
        for params in (
            {"stream_options": {"include_usage": "yes"}},
            {"stream_options": ["include_usage"]},
            {"parallel_tool_calls": "false"},
            {"stream": 1},
            {"reasoning_effort": False},
            {"tools": {}},
            {"response_format": {"type": "json_schema", "json_schema": {}}},
            {"response_format": {"type": "json_schema", "json_schema": {"schema": False}}},
            {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "invalid"}}}},
        ):
            with self.subTest(params=params), self.assertRaises(provider.CopilotError) as raised:
                await provider._complete("test", self.messages, params, 10)
            self.assertEqual(raised.exception.status_code, 400)
        self.assertFalse(self.sessions)

    async def test_invalid_timeout_is_not_silently_replaced(self):
        import httpx

        for timeout in (0, -1, float("nan"), float("inf"), httpx.Timeout(None)):
            with self.subTest(timeout=timeout), self.assertRaises(provider.CopilotError) as raised:
                await provider.CopilotProvider().acompletion("test", self.messages, timeout=timeout)
            self.assertEqual(raised.exception.status_code, 400)
        self.assertFalse(self.sessions)

    async def test_parallel_false_is_enforced_on_handoff(self):
        second = {"type": "function", "function": {**self.tools[0]["function"], "name": "other"}}
        with self.assertRaises(provider.CopilotError):
            await provider._request(
                "test", self.messages, {"tools": [*self.tools, second], "parallel_tool_calls": False}, 10,
            )

    async def test_capability_flags_override_advertised_reasoning_efforts(self):
        self.mode = "text"
        provider._CATALOG["test"]["supports_reasoning_effort"] = False
        with self.assertRaises(ValueError):
            await provider._request("test", self.messages, {"reasoning_effort": "high"}, 10)
        self.assertFalse(self.sessions)
        await provider._request(
            "test", self.messages, {"reasoning_effort": "high", "_mantis_reasoning_hint": True}, 10,
        )
        self.assertIsNone(self.sessions[-1].options["inference"]["reasoning_effort"])

    async def test_tool_incapable_model_is_rejected_before_inference(self):
        provider._CATALOG["test"]["supports_tool_calls"] = False
        with self.assertRaises(ValueError):
            await provider._request("test", self.messages, {"tools": self.tools}, 10)
        self.assertFalse(self.sessions)

    async def test_catalog_accepts_missing_sdk_capabilities_and_preserves_explicit_false(self):
        from copilot.rpc import Model, ModelCapabilities, ModelCapabilitiesSupports

        models = [
            Model(id="unknown", name="Unknown", capabilities=ModelCapabilities()),
            Model(
                id="restricted", name="Restricted", supported_reasoning_efforts=["high"],
                capabilities=ModelCapabilities(supports=ModelCapabilitiesSupports(
                    reasoning_effort=False, tool_calls=False,
                )),
            ),
        ]
        entries = await provider._catalog(NS(list_models=mock.AsyncMock(return_value=models)))
        self.assertIsNone(entries[0]["supports_tool_calls"])
        self.assertFalse(entries[1]["supports_reasoning_effort"])
        self.assertFalse(entries[1]["supports_tool_calls"])

    async def test_nontext_input_is_rejected(self):
        with self.assertRaises(ValueError):
            provider._messages([{"role": "user", "content": [{"type": "image_url", "image_url": "test"}]}])

    async def test_default_model_is_pinned_before_first_inference(self):
        provider._DEFAULT_MODEL = None
        self.mode = "text"
        result = await provider._request("default", self.messages, {}, 10)
        self.assertNotIn("model", self.sessions[0].options)
        self.assertEqual(self.sessions[1].options["model"], "test")
        self.assertTrue(all(session.closed for session in self.sessions))
        self.assertEqual(result.model, "copilot/test")
        self.assertEqual(provider.resolve_model("copilot/default"), "copilot/test")

    async def test_default_model_capabilities_are_resolved_before_reasoning_dispatch(self):
        provider._DEFAULT_MODEL = None
        provider._CATALOG["test"]["reasoning_efforts"] = []
        self.mode = "text"
        with self.assertRaises(ValueError):
            await provider._request("default", self.messages, {"reasoning_effort": "high"}, 10)
        self.assertEqual(len(self.sessions), 1)
        self.assertFalse(self.sessions[0].started.is_set())
        self.assertTrue(self.sessions[0].closed)

    async def test_concurrent_default_discovery_pins_one_model_before_inference(self):
        provider._DEFAULT_MODEL = None
        for model in ("first", "second"):
            provider._CATALOG[model] = {"reasoning_efforts": []}
        arrivals = 0
        ready = asyncio.Event()

        async def get_events():
            nonlocal arrivals
            arrivals += 1
            selected = "first" if arrivals == 1 else "second"
            if arrivals == 2:
                ready.set()
            await ready.wait()
            return [event("session.start", selected_model=selected)]

        self.mode = "text"
        with mock.patch.object(FakeSession, "get_events", side_effect=get_events):
            responses = await asyncio.gather(*[
                provider._request("default", self.messages, {}, 10) for _ in range(2)
            ])
        self.assertEqual(len(self.sessions), 4)
        self.assertEqual(
            {session.options["model"] for session in self.sessions if "model" in session.options},
            {provider._DEFAULT_MODEL},
        )
        self.assertEqual({response.model for response in responses}, {f"copilot/{provider._DEFAULT_MODEL}"})
        self.assertTrue(all(session.closed for session in self.sessions))

    async def test_failed_calls_charge_reported_usage(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        controller = BudgetController(BudgetConfig(cache_discount=1))
        token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
        try:
            self.mode = "error"
            with self.assertRaises(provider.CopilotError):
                await provider._request("test", self.messages, {}, 10)
            self.assertEqual(controller.accumulated_tokens, 120)
            self.assertEqual(controller.llm_calls, 1)
        finally:
            current_run_context.reset(token)

    async def test_rpc_failure_charges_once(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        controller = BudgetController(BudgetConfig(cache_discount=1))
        token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
        try:
            self.mode = "rpc_error"
            with self.assertRaises(provider.CopilotError):
                await provider._request("test", self.messages, {}, 10)
            self.assertEqual(controller.accumulated_tokens, 120)
            self.assertEqual(controller.llm_calls, 1)
            self.assertTrue(self.sessions[0].closed)
        finally:
            current_run_context.reset(token)

    async def test_failed_attempts_charge_zero_usage_and_unexpected_exceptions(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        for mode, tokens in (("zero_usage_error", 0), ("value_error", 120), ("cleanup_error", 120)):
            controller = BudgetController(BudgetConfig(cache_discount=1))
            token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
            try:
                self.mode = mode
                with self.subTest(mode=mode), self.assertRaises((ValueError, RuntimeError)):
                    await provider._request("test", self.messages, {}, 10)
                self.assertEqual(controller.accumulated_tokens, tokens)
                self.assertEqual(controller.llm_calls, 1)
                self.assertTrue(self.sessions[-1].closed)
            finally:
                current_run_context.reset(token)

    async def test_unexpected_extra_turns_charge_all_reported_tokens_and_calls(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        controller = BudgetController(BudgetConfig(cache_discount=1))
        token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
        try:
            self.mode = "multiple_turns"
            with self.assertRaises(provider.CopilotError):
                await provider._request("test", self.messages, {}, 10)
            self.assertEqual(controller.accumulated_tokens, 180)
            self.assertEqual(controller.llm_calls, 2)
        finally:
            current_run_context.reset(token)

    async def test_duplicate_usage_events_are_not_charged_twice(self):
        self.mode = "duplicate_events"
        response = await provider._request("test", self.messages, {"tools": self.tools}, 10)
        self.assertEqual(response.usage.total_tokens, 120)

    async def test_cancelled_and_invalid_streams_charge_usage_once(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        for mode in ("cancel", "text", "mismatch"):
            controller = BudgetController(BudgetConfig(cache_discount=1))
            token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
            try:
                self.mode = mode
                stream = provider.CopilotProvider().astreaming("test", self.messages)
                if mode == "mismatch":
                    with self.assertRaises(provider.CopilotError):
                        _ = [chunk async for chunk in stream]
                else:
                    await anext(stream)
                    await stream.aclose()
                self.assertEqual(controller.accumulated_tokens, 120, mode)
                self.assertEqual(controller.llm_calls, 1, mode)
                self.assertTrue(self.sessions[-1].closed)
            finally:
                current_run_context.reset(token)

    async def test_completed_stream_leaves_usage_accounting_to_adk(self):
        from core.budget import BudgetConfig, BudgetController
        from core.context import RunContext, current_run_context

        controller = BudgetController(BudgetConfig(cache_discount=1))
        token = current_run_context.set(RunContext(jail_dir="/synthetic", db_path="", budget_controller=controller))
        try:
            self.mode = "text"
            chunks = [chunk async for chunk in provider.CopilotProvider().astreaming("test", self.messages)]
            self.assertEqual(sum(chunk["usage"]["total_tokens"] for chunk in chunks if chunk["usage"]), 120)
            self.assertEqual(controller.accumulated_tokens, 0)
            self.assertEqual(controller.llm_calls, 0)
        finally:
            current_run_context.reset(token)


class CopilotConfigurationTest(unittest.TestCase):
    def test_explicit_copilot_route_needs_no_other_provider_credentials(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            model, kwargs = get_llm_kwargs("copilot/test", reasoning_effort="high")
        self.assertEqual(model, "copilot/test")
        self.assertEqual(kwargs["reasoning_effort"], "high")
        self.assertNotIn("vertex_project", kwargs)
        self.assertNotIn("max_tokens", kwargs)

    def test_incompatible_endpoint_and_output_cap_are_rejected(self):
        with self.assertRaises(ValueError):
            get_llm_kwargs("copilot/test", api_base="https://example.invalid")
        with mock.patch.dict(os.environ, {"LLM_MAX_TOKENS": "10"}), self.assertRaises(ValueError):
            get_llm_kwargs("copilot/test")
        for timeout in (-1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                get_llm_kwargs("copilot/test", timeout=timeout)

    def test_registration_is_idempotent(self):
        provider.register()
        provider.register()
        self.assertEqual(sum(entry["provider"] == "copilot" for entry in litellm.custom_provider_map), 1)

    def test_paid_preflight_uses_sdk_without_unsupported_output_cap(self):
        from scripts.configure import _probe_llm_reachability

        with mock.patch("litellm.completion", return_value=NS(choices=[NS()])) as completion:
            ok, _ = _probe_llm_reachability("copilot/test", {})
        self.assertTrue(ok)
        self.assertNotIn("max_tokens", completion.call_args.kwargs)


@unittest.skipUnless(os.environ.get("MANTIS_COPILOT_E2E") == "1", "Paid Copilot checks are opt-in")
class CopilotLiveTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_adk_tool_roundtrip_and_structured_verdict(self):
        from google.adk.agents import LlmAgent
        from google.adk.runners import InMemoryRunner
        from google.adk.agents.run_config import RunConfig
        from google.genai import types
        from pydantic import BaseModel
        from core.config import ResilientLiteLlm

        calls = []

        def lookup(key: str) -> dict:
            """Look up one synthetic value, using key alpha or beta."""
            calls.append(key)
            return {"value": {"alpha": 20, "beta": 22}[key]}

        class Answer(BaseModel):
            answer: int

        _, kwargs = get_llm_kwargs(os.environ.get("MANTIS_COPILOT_TEST_MODEL", "copilot/default"))
        agent = LlmAgent(
            name="synthetic_copilot_verification", model=ResilientLiteLlm(**kwargs),
            instruction="Look up alpha and beta using lookup, then return their sum. Do not guess the values.",
            tools=[lookup], output_schema=Answer,
        )
        runner = InMemoryRunner(agent=agent)
        usage = {"tokens": 0, "calls": 0}
        try:
            session = await runner.session_service.create_session(app_name=runner.app_name, user_id="test")
            output = ""
            async for item in runner.run_async(
                user_id="test", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="Return the sum.")]),
                run_config=RunConfig(max_llm_calls=5),
            ):
                if item.usage_metadata:
                    usage["tokens"] += int(item.usage_metadata.total_token_count or 0)
                    usage["calls"] += 1
                if item.is_final_response() and item.content:
                    output = "".join(part.text or "" for part in item.content.parts)
            self.assertEqual(Answer.model_validate_json(output).answer, 42)
            self.assertEqual(sorted(calls), ["alpha", "beta"])
        finally:
            await runner.close()
            usage["model"] = provider._DEFAULT_MODEL
            print(f"COPILOT_ACCEPTANCE_USAGE={json.dumps(usage)}", flush=True)
