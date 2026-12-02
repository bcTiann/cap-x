"""Tests for observed request purpose and round boundaries without robot or network."""

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import requests

from capx.harness.telemetry import observation_fields, observe_model_request, observe_phase
from capx.web.dashboard_instrumentation import trace_evaluation


URL = "http://127.0.0.1:1/v1/chat/completions"
MODEL = "Qwen/Qwen3.8-27B"


def unpack(stream):
    return [json.loads(line.split("\t", 1)[1]) for line in stream.getvalue().splitlines()]


def json_reply(content):
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    return response


def stream_reply():
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    items = [
        {"id": "fixture", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
        {"id": "fixture", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "fixture", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}},
    ]
    raw = "".join(f"data: {json.dumps(item)}\n\n" for item in items) + "data: [DONE]\n\n"
    response.raw = io.BytesIO(raw.encode())
    return response


class PurposeTest(TestCase):
    def test_shared_qwen_purpose_does_not_change_wire_requests(self):
        data = json.dumps({"model": MODEL, "messages": [], "chat_template_kwargs": {"enable_thinking": True}})

        def run(structured_rounds):
            requests_made = []
            stream = io.StringIO()

            def reply(url, **options):
                requests_made.append((url, options))
                return stream_reply()

            with patch("requests.post", reply):
                with trace_evaluation(URL, URL, MODEL, (), stream, stream_qwen=True,
                                      structured_rounds=structured_rounds) as (post, _, observe):
                    for round_number, phase, purpose in (
                        (1, "coding", "coding"), (1, "visual_feedback", "visual_differencing"),
                    ):
                        with observe_phase(observe, phase, round_number=round_number):
                            with observe_model_request(purpose):
                                response = post(URL, data=data, headers={}, timeout=5)
                        self.assertEqual(response.json()["choices"][0]["message"]["content"], "ok")
            return requests_made, unpack(stream)

        legacy, unstructured = run(False)
        observed, events = run(True)
        self.assertEqual(legacy, observed)
        self.assertTrue(all(options["stream"] for _, options in observed))
        self.assertTrue(all(row["role"] == "coding" for row in unstructured))
        self.assertTrue(all("purpose" not in row and "phase" not in row for row in unstructured))

        requests_observed = [row for row in events if row["type"] == "request"]
        self.assertEqual([row["role"] for row in requests_observed], ["coding", "visual_differencing"])
        self.assertEqual([row["purpose"] for row in requests_observed], ["coding", "visual_differencing"])
        self.assertEqual([row["phase"] for row in requests_observed], ["coding", "visual_feedback"])
        for request in requests_observed:
            chain = [row for row in events if row.get("request_id") == request["request_id"]]
            self.assertEqual([row["type"] for row in chain], ["request", "delta", "reply"])
            expected = {key: request[key] for key in ("round", "phase", "purpose", "role", "provider", "model_id")}
            self.assertEqual(expected["provider"], "qwen")
            self.assertEqual(expected["model_id"], MODEL)
            self.assertTrue(all({key: row[key] for key in expected} == expected for row in chain))

    def test_probe_role_is_explicit_without_a_round_and_context_unwinds(self):
        stream = io.StringIO()
        with patch("requests.post", return_value=json_reply("green")):
            with trace_evaluation(URL, URL, MODEL, (), stream, structured_rounds=True) as (post, _, _):
                with self.assertRaisesRegex(ValueError, "fixture"):
                    with observe_phase(None, "preflight"):
                        with observe_model_request("vision_probe", role="visual_differencing"):
                            post(URL, json={"model": MODEL})
                            raise ValueError("fixture")
                self.assertEqual(observation_fields(), {})
                post(URL, json={"model": "example-project/custom"})
        first, second = [row for row in unpack(stream) if row["type"] == "request"]
        self.assertEqual((first["purpose"], first["role"], first["phase"]),
                         ("vision_probe", "visual_differencing", "preflight"))
        self.assertNotIn("round", first)
        self.assertNotIn("phase", second)
        self.assertNotIn("provider", second)
        self.assertEqual(second["model_id"], "example-project/custom")

    def test_distinct_endpoint_fallback_without_purpose(self):
        stream = io.StringIO()
        vdm_url = URL.replace(":1/", ":2/")
        with patch("requests.post", return_value=json_reply("motion")):
            with trace_evaluation(URL, vdm_url, "openai/codex-cli-vdm", (), stream,
                                  structured_rounds=True) as (post, _, _):
                post(vdm_url, json={"model": "openai/codex-cli-vdm"})
        request = unpack(stream)[0]
        self.assertEqual((request["role"], request["provider"]), ("visual_differencing", "codex"))
        self.assertNotIn("round", request)
        self.assertNotIn("phase", request)


class RoundHarnessTest(TestCase):
    def test_real_harness_scopes_shared_model_calls_without_changing_outcome(self):
        import numpy as np
        from capx.harness.settings import TrialOptions
        from capx.harness.trial import _run_single_trial
        from capx.llm.client import ModelRequestOptions
        from capx.utils.execution_logger import log_step, log_step_update

        args = SimpleNamespace(
            model=MODEL, server_url=URL, api_key=None, max_tokens=1024, temperature=0,
            reasoning_effort="medium", debug=False, visual_differencing_model=MODEL,
            visual_differencing_model_server_url=URL, visual_differencing_model_api_key=None,
            use_legacy_multi_turn_decision_prompt=True,
        )

        def run(root, observe_enabled):
            stream = io.StringIO()
            calls = []
            executed = []
            answers = iter(["Initial description", "```python\nprint('fixture')\n```", "Scene changed", "FINISH"])

            def reply(url, **options):
                calls.append((url, options))
                return json_reply(next(answers))

            class Env:
                low_level_env = object()

                def reset(self, **_):
                    return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "fixture"}]}]}, {}

                def render(self):
                    return np.full((32, 32, 3), len(executed) * 100, dtype=np.uint8)

                def step(self, code):
                    executed.append(code)
                    if observe_enabled:
                        handle = log_step("move", "started", status="started")
                        log_step_update("done", step=handle, status="succeeded")
                    return self.reset()[0], 0.5, False, False, {
                        "sandbox_rc": 0, "stdout": "fixture output", "stderr": "", "task_completed": False,
                    }

            with patch("requests.post", reply), patch("capx.harness.trial.VLM_MODELS", [MODEL]):
                with trace_evaluation(URL, URL, MODEL, (), stream, structured_rounds=observe_enabled) as (
                    post, _frame, observe
                ):
                    request = ModelRequestOptions(post=post)
                    result = _run_single_trial(Env(), 3, args, {
                        "output_dir": str(root), "use_visual_feedback": True, "use_img_differencing": True,
                        "record_video": False, "use_oracle_code": False, "use_parallel_ensemble": False,
                        "trial_options": TrialOptions(
                            max_code_blocks=2, coding_request=request, visual_request=request,
                            observer=observe if observe_enabled else None,
                        ),
                    }, "{executed_code}\n{console_stdout}\n{console_stderr}")
            response_log, = root.glob("*/all_responses.json")
            finish = json.loads(response_log.read_text())[-1]["decision"]
            return calls, executed, result, unpack(stream), finish

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observed_root, legacy_root = root / "observed", root / "legacy"
            observed_root.mkdir()
            legacy_root.mkdir()
            legacy_calls, legacy_steps, legacy, _, legacy_finish = run(legacy_root, False)
            observed_calls, observed_steps, observed, events, observed_finish = run(observed_root, True)
        self.assertEqual(observed_calls, legacy_calls)
        self.assertEqual(observed_steps, legacy_steps)
        self.assertEqual((legacy_finish, observed_finish), ("finish", "finish"))
        for key in ("success", "reward", "task_completed", "terminated", "truncated", "sandbox_rc",
                    "num_finishes", "num_regenerations", "num_code_blocks"):
            self.assertEqual(getattr(legacy, key), getattr(observed, key))

        requests_observed = [event for event in events if event["type"] == "request"]
        self.assertEqual([(e["round"], e["phase"], e["purpose"]) for e in requests_observed], [
            (1, "initial_observation", "visual_differencing"),
            (1, "coding", "coding"),
            (1, "visual_feedback", "visual_differencing"),
            (2, "coding", "coding"),
        ])
        markers = [event for event in events if event.get("kind") == "round.phase"]
        self.assertEqual([(e["round"], e["phase"]) for e in markers], [
            (1, "initial_observation"), (1, "coding"), (1, "execution"), (1, "visual_feedback"), (2, "coding"),
        ])
        executions = [event for event in events if event.get("kind") in {
            "execution.started", "tool.step", "execution.finished",
        }]
        self.assertEqual([e["kind"] for e in executions], [
            "execution.started", "tool.step", "tool.step", "execution.finished",
        ])
        self.assertTrue(all((e["round"], e["phase"], e["block_id"]) == (1, "execution", "1") for e in executions))
