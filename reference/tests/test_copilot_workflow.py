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

import copy
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from collections import defaultdict, deque
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

_REF_ROOT = Path(__file__).resolve().parent.parent
if str(_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(_REF_ROOT))

from google.adk.apps import App, ResumabilityConfig
from google.adk.environment import ExecutionResult
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

import main as mantis_main
from core import copilot_provider as provider
from core.budget import BudgetConfig, BudgetController, BudgetExceededError
from core.context import RunContext, current_run_context
from core.database import init_db, read_artifact, read_findings
from core.graph_loader import load_workflow_from_json
from tests.test_cl5_sandbox_gates import _StubDynamicEnv
from tests.test_copilot_provider import FakeSession, event
from tools.sandbox_tools import MANTIS_SENTINEL_TOKEN


_MODEL = "workflow-fixture"
_SOURCE = (
    "import os\n"
    "from pathlib import Path\n"
    "\n"
    "def fixture_only(value):\n"
    '    if value == "fixture-only":\n'
    '        Path(os.environ["MANTIS_SENTINEL_FILE"]).write_text(\n'
    '            "MANTIS_REACHED_ENTRYPOINT:" + os.environ["MANTIS_SENTINEL_NONCE"])\n'
    '        return "accepted"\n'
    '    return "rejected"\n'
    "\n"
    'if __name__ == "__main__":\n'
    '    print(fixture_only("fixture-only"))\n'
)
_DIFF = (
    "--- a/app.py\n+++ b/app.py\n@@ -4,3 +4,3 @@\n"
    " def fixture_only(value):\n"
    '-    if value == "fixture-only":\n'
    "+    if False:\n"
    '         Path(os.environ["MANTIS_SENTINEL_FILE"]).write_text(\n'
)


class _WorkflowSession(FakeSession):
    async def disconnect(self):
        self.closed = True

    async def send_and_wait(self, prompt, **kwargs):
        self.prompt = json.loads(prompt)
        self.stage = current_run_context.get().active_node
        self.owner.requests[self.stage].append(self)
        steps = self.owner.steps[self.stage]
        self.owner.assertTrue(steps, f"Unexpected SDK request for {self.stage}")
        answer = steps.popleft()
        if callable(answer):
            answer = answer(self)
        self.callback(event("assistant.turn_start"))
        self.callback(event(
            "assistant.usage", input_tokens=100, output_tokens=20,
            cache_read_tokens=30, reasoning_tokens=4, model=_MODEL,
        ))
        if isinstance(answer, tuple):
            name, args = answer
            definitions = {tool.name: tool for tool in self.options["tools"]["definitions"]}
            self.owner.assertIn(name, definitions)
            before = self.owner.side_effects()
            call_id = f"sdk-{len(self.owner.sessions)}"
            definitions[name].handler(NS(
                tool_name=name, tool_call_id=call_id, arguments=args,
            ))
            self.owner.assertEqual(self.owner.side_effects(), before)
            self.owner.handoffs.append((self.stage, call_id, name, args))
            return NS(data=NS(content=f"{self.stage.upper()}_TOOL_DELIBERATION"))
        text = json.dumps(answer) if isinstance(answer, dict) else answer
        return NS(data=NS(content=text))


class CopilotWorkflowTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(
            prefix="copilot-workflow-", dir=Path(__file__).parent,
        )
        self.addCleanup(self.directory.cleanup)
        self.case_number = 0
        self.sessions = []
        self.requests = defaultdict(list)
        self.handoffs = []
        self.executions = []
        self.patch_attempts = []
        self.steps = {}
        self.enterContext(mock.patch.dict(provider._CATALOG, {
            _MODEL: {"reasoning_efforts": ["low", "medium", "high"]},
        }))
        self.enterContext(mock.patch.dict(os.environ, {
            "MANTIS_LLM_STREAM": "0", "MANTIS_LLM_MAX_PATIENCE_SECONDS": "1",
        }))
        self.enterContext(mock.patch.dict(mantis_main._SPEND_REPORT, {}, clear=True))

        owner = self

        class Client:
            async def create_session(self, **options):
                session = _WorkflowSession(options)
                session.owner = owner
                owner.sessions.append(session)
                return session

        @asynccontextmanager
        async def client():
            yield Client(), str(Path(self.directory.name) / "sdk")

        self.enterContext(mock.patch.object(provider, "_client", client))

    def side_effects(self):
        return (
            read_findings(self.ctx.db_path, run_id=self.ctx.run_id),
            copy.deepcopy(self.ctx.finding_evidence), self.ctx.patch_applied,
            list(self.executions), list(self.patch_attempts),
        )

    def finding_id(self, title="Controlled fixture branch"):
        return next(
            int(row["id"]) for row in read_findings(self.ctx.db_path, run_id=self.ctx.run_id)
            if row["title"] == title
        )

    def verdict(self, stage):
        primary = self.finding_id()
        entries = [{"finding_id": primary, "route": "confirmed" if stage == "reviewer" else "viable",
                    "reason": "Controlled fixture branch is present."}]
        if self.multi:
            if stage == "reviewer":
                entries.extend([
                    {"finding_id": self.finding_id("Fixture non-viable branch"),
                     "route": "confirmed", "reason": "Review separately."},
                    {"finding_id": self.finding_id("Fixture dismissed branch"),
                     "route": "false_positive", "reason": "Controlled negative case."},
                    {"finding_id": self.finding_id("Fixture unproven branch"),
                     "route": "confirmed", "reason": "Needs its own dynamic evidence."},
                ])
            else:
                entries.extend([
                    {"finding_id": self.finding_id("Fixture non-viable branch"),
                     "route": "non_viable", "reason": "Controlled unreachable case."},
                    {"finding_id": self.finding_id("Fixture omitted branch"),
                     "route": "viable", "reason": "Must not bypass reviewer omission."},
                    {"finding_id": self.finding_id("Fixture unproven branch"),
                     "route": "viable", "reason": "Needs its own dynamic evidence."},
                ])
        return {
            "route": "false_positive" if stage == "reviewer" else "non_viable",
            "reason": f"{stage.upper()}_PRIVATE_REASON", "finding_verdicts": entries,
        }

    def evidence_call(self, _session):
        return ("run_sandbox_with_evidence", {
            "command": "python3 app.py", "finding_id": self.finding_id(),
        })

    def patch_record(self, _session):
        return ("record_patch", {
            "finding_id": self.finding_id(), "patch_diff": _DIFF,
            "reattack_status": "failed_to_bypass", "remediation": "Disable the fixture-only branch.",
        })

    def calibration(self, session):
        match = re.search(r"Finding ID: (\d+)", json.dumps(session.prompt))
        self.assertIsNotNone(match)
        session.calibrated_id = int(match.group(1))
        return ("set_model_response", {
            "finding_id": 999999, "mantis_risk_score": 2.4, "priority": "LOW",
            "impact_score": 2, "likelihood_score": 2, "inferred_exposure": "INTERNAL",
            "reasoning": "Controlled SDK calibration, not fallback scoring.",
            "executive_summary": "Fixture-only result.",
        })

    async def prepare(self, *, reproduction="sidecar", outcome="reject", multi=False,
                      premature=False, forbidden=False, real_sandbox=False):
        self.case_number += 1
        root = Path(self.directory.name) / str(self.case_number)
        target = root / "fixture"
        target.mkdir(parents=True)
        (target / "app.py").write_text(_SOURCE, encoding="utf-8")
        db = str(root / "knowledge.db")
        init_db(db)
        self.ctx = RunContext(
            jail_dir=str(target), target_file=str(target), path_root=str(target),
            db_path=db, run_id=f"controlled-{self.case_number}", model=f"copilot/{_MODEL}",
            enable_memory=False, enable_context_cache=False, enable_narrative_report=True,
        )
        self.multi = multi
        self.requests.clear()
        self.handoffs.clear()
        self.executions.clear()
        self.patch_attempts.clear()
        self.sessions.clear()

        async def execute(command, timeout, env, files):
            stage = current_run_context.get().active_node
            self.executions.append((stage, command))
            mode = reproduction if stage == "reproducer" else outcome
            if mode in ("sidecar", "bypass", "wrong_nonce"):
                nonce = env["MANTIS_SENTINEL_NONCE"] if mode != "wrong_nonce" else "not-the-nonce"
                files[env["MANTIS_SENTINEL_FILE"]] = f"{MANTIS_SENTINEL_TOKEN}:{nonce}\n"
            setup_failure = mode == "setup_error"
            return ExecutionResult(
                stdout=MANTIS_SENTINEL_TOKEN if mode == "stdout" else "controlled fixture",
                stderr="python3: command not found" if setup_failure else "",
                exit_code=127 if setup_failure else 0, timed_out=False,
            )

        sandbox = _StubDynamicEnv(execute, files={"/workspace/app.py": _SOURCE})

        async def apply(diff):
            self.patch_attempts.append(diff)
            return "exit=1\npatch rejected" if outcome == "failed_apply" else "exit=0\npatched"

        sandbox.apply_patch = apply
        if real_sandbox:
            from core.environments.microsandbox_env import MicrosandboxEnvironment

            sandbox = MicrosandboxEnvironment(target_path=str(target), timeout_seconds=30)
            self.addAsyncCleanup(sandbox.close)
            await sandbox.initialize()
        self.ctx.sandbox = sandbox
        self.source = target / "app.py"
        self.recipe = root / "workflow.json"
        spec = json.loads((_REF_ROOT / "workflow.json").read_text(encoding="utf-8"))
        selected = {
            "explorer", "researcher", "findings_gate", "reviewer", "reviewer_classifier",
            "critic", "critic_classifier", "reproducer", "repro_classifier",
            "patcher", "calibrator", "reporter",
        }
        spec["nodes"] = [node for node in spec["nodes"] if node["id"] in selected]
        next(node for node in spec["nodes"] if node["id"] == "explorer").pop("fork_from")
        spec["edges"] = [
            edge for edge in spec["edges"]
            if edge["from"] in selected and edge["to"] in selected
        ] + [
            {"from": "START", "to": "explorer"},
            {"from": "findings_gate", "to": "reviewer", "on": "__DEFAULT__"},
            {"from": "repro_classifier", "to": "patcher", "on": "success"},
            {"from": "calibrator", "to": "reporter"},
        ]
        spec["config"].update({
            "db_path": db, "default_model": f"copilot/{_MODEL}", "fast_model": f"copilot/{_MODEL}",
            "retry_attempts": 0, "enable_context_cache": False,
            "sandbox": {"type": "microsandbox"},
        })
        self.recipe.write_text(json.dumps(spec), encoding="utf-8")
        titles = ["Controlled fixture branch"]
        if multi:
            titles.extend([
                "Fixture non-viable branch", "Fixture dismissed branch",
                "Fixture omitted branch", "Fixture unproven branch",
            ])
        findings = [{
            "title": title, "severity": "LOW", "filepath": "app.py", "line_numbers": [5],
            "code_paths": ["app.py:5:fixture_only"], "description": f"{title}: harmless test-only switch.",
            "remediation": "Disable the fixture-only branch.",
        } for title in titles]
        patcher = [self.patch_record] if premature else []
        if outcome != "no_patch":
            patcher.append(("apply_patch", {"diff_content": _DIFF}))
        patcher.extend([self.evidence_call, self.patch_record, "PATCHER_PRIVATE_CONTEXT"])
        self.steps = {
            "explorer": deque([("read_file", {"filepath": "app.py"}), "EXPLORER_SHARED_CONTEXT"]),
            "researcher": deque([
                ("report_findings", {"report": {"findings": findings}}), "RESEARCHER_PRIVATE_CONTEXT",
            ]),
            "reviewer": deque([
                ("get_findings", {}), lambda _: self.verdict("reviewer"),
            ]),
            "critic": deque([
                ("get_findings", {}), lambda _: self.verdict("critic"),
            ]),
            "reproducer": deque([
                self.evidence_call, {"route": "success", "reason": "REPRODUCER_PRIVATE_REASON"},
            ]),
            "patcher": deque(patcher),
            "calibrator": deque([self.calibration] * (3 if multi else 1)),
            "reporter": deque([
                ("get_findings", {}),
                ("generate_report", {"report": {
                    "executive_summary": "Controlled fixture report.", "critical_findings_count": 0,
                    "recommendations": ["Disable the fixture-only branch."],
                }}),
                "REPORTER_COMPLETE",
            ]),
        }
        if forbidden:
            self.steps["reviewer"].appendleft(("report_findings", {"report": {"findings": findings}}))

    def runner(self, sessions):
        workflow, _ = load_workflow_from_json(str(self.recipe), load_local=False)
        return Runner(
            app=App(name=mantis_main.APP_NAME, root_agent=workflow,
                    resumability_config=ResumabilityConfig(is_resumable=True)),
            session_service=sessions,
        )

    async def drive(self, sessions=None, *, max_calls=80):
        sessions = sessions or InMemorySessionService()
        runner = self.runner(sessions)
        budget = BudgetController(
            BudgetConfig(max_llm_calls=max_calls, max_tokens=1000000, cache_discount=1),
            run_id=self.ctx.run_id,
        )
        self.ctx.budget_controller = budget
        token = current_run_context.set(self.ctx)
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                failed = await mantis_main.execute_sub_task(
                    runner, sessions, self.ctx.target_file, self.ctx.run_id,
                    db_path=self.ctx.db_path, budget_controller=budget,
                )
        finally:
            current_run_context.reset(token)
            await runner.close()
        session_id = (
            f"session_run_{self.ctx.run_id}_"
            + hashlib.sha256(self.ctx.target_file.encode()).hexdigest()[:8]
        )
        session = await sessions.get_session(
            app_name=mantis_main.APP_NAME, user_id=mantis_main.USER_ID, session_id=session_id,
        )
        return failed, session, budget

    def rows(self):
        return {
            row["title"]: row for row in read_findings(self.ctx.db_path, run_id=self.ctx.run_id)
        }

    def responses(self, session, name):
        return [
            part.function_response for ev in session.events if not ev.partial and ev.content
            for part in ev.content.parts or []
            if part.function_response and part.function_response.name == name
        ]

    def routes(self, session):
        return {
            ev.node_info.path.rsplit("/", 1)[-1].split("@", 1)[0]: ev.actions.route
            for ev in session.events if ev.node_info and ev.actions and ev.actions.route
        }

    async def test_judgments_patch_calibration_report_and_independent_contexts(self):
        await self.prepare(multi=True, premature=True)
        failed, session, budget = await self.drive()
        self.assertFalse(failed)
        rows = self.rows()
        self.assertEqual({title: row["status"] for title, row in rows.items()}, {
            "Controlled fixture branch": "patch_verified",
            "Fixture non-viable branch": "non_viable",
            "Fixture dismissed branch": "false_positive",
            "Fixture omitted branch": "reported",
            "Fixture unproven branch": "static_confirmed",
        })
        self.assertEqual(rows["Controlled fixture branch"]["patch_status"], "VERIFIED_SECURE")
        patch_results = self.responses(session, "record_patch")
        self.assertIn("VERIFICATION_INCOMPLETE", json.dumps(patch_results[0].response))
        self.assertIn("VERIFIED_SECURE", json.dumps(patch_results[1].response))
        self.assertEqual(self.ctx.promoted_finding_ids, {
            self.finding_id(), self.finding_id("Fixture unproven branch"),
        })
        self.assertEqual(set(self.ctx.finding_evidence), {str(self.finding_id())})
        routes = self.routes(session)
        self.assertEqual(routes["reviewer_classifier"], "confirmed")
        self.assertEqual(routes["critic_classifier"], "viable")
        self.assertEqual(routes["repro_classifier"], "success")
        for title in ("Controlled fixture branch", "Fixture omitted branch", "Fixture unproven branch"):
            self.assertEqual(rows[title]["mantis_risk_score"], 2.4)
        self.assertEqual(
            {request.calibrated_id for request in self.requests["calibrator"]},
            {self.finding_id(), self.finding_id("Fixture omitted branch"),
             self.finding_id("Fixture unproven branch")},
        )
        for request in self.requests["calibrator"]:
            self.assertEqual(len(request.prompt["messages"]), 1)
        report = json.loads(read_artifact(
            self.ctx.db_path, artifact_type="report", run_id=self.ctx.run_id,
            resource=self.ctx.target_file,
        ))
        self.assertEqual(report["executive_summary"], "Controlled fixture report.")
        self.assertEqual(budget.llm_calls, len(self.sessions))
        self.assertEqual(budget.accumulated_tokens, len(self.sessions) * 120)
        for stage, excluded in (
            ("reviewer", ["RESEARCHER_PRIVATE_CONTEXT"]),
            ("critic", ["RESEARCHER_PRIVATE_CONTEXT", "REVIEWER_PRIVATE_REASON"]),
            ("reproducer", ["REVIEWER_PRIVATE_REASON", "CRITIC_PRIVATE_REASON"]),
            ("patcher", ["REPRODUCER_TOOL_DELIBERATION", "RESEARCHER_PRIVATE_CONTEXT"]),
        ):
            request = json.dumps(self.requests[stage][0].prompt)
            for marker in excluded:
                self.assertNotIn(marker, request)
            if stage != "patcher":
                self.assertIn("EXPLORER_SHARED_CONTEXT", request)
        calls = {
            part.function_call.id: part.function_call
            for ev in session.events if not ev.partial and ev.content
            for part in ev.content.parts or [] if part.function_call
        }
        for stage, call_id, name, args in self.handoffs:
            if stage == "calibrator":
                continue
            self.assertEqual(calls[call_id].name, name)
            self.assertEqual(dict(calls[call_id].args), args)
            response = next(
                response for response in self.responses(session, name) if response.id == call_id
            )
            wire_result = next(
                message for request in self.requests[stage]
                for message in request.prompt["messages"]
                if message.get("role") == "tool" and message.get("tool_call_id") == call_id
            )
            self.assertEqual(json.loads(wire_result["content"]), response.response)
        self.assertTrue(all(request.closed for request in self.sessions))
        self.assertEqual(self.source.read_text(encoding="utf-8"), _SOURCE)

    async def test_prefix_judges_reask_for_structured_output_before_routing(self):
        await self.prepare()
        for stage in ("reviewer", "critic"):
            self.steps[stage].insert(1, f"Unstructured {stage} fixture answer.")
        failed, _session, budget = await self.drive()
        self.assertFalse(failed)
        for stage in ("reviewer", "critic"):
            self.assertEqual(len(self.requests[stage]), 3)
            self.assertIn(
                "neither a tool call nor a valid",
                json.dumps(self.requests[stage][-1].prompt["messages"][-1]),
            )
        self.assertEqual(self.rows()["Controlled fixture branch"]["status"], "patch_verified")
        self.assertEqual(budget.accumulated_tokens, len(self.sessions) * 120)

    async def test_structured_dismissals_take_the_classifier_fallback_edges(self):
        for stage, status in (("reviewer", "false_positive"), ("critic", "non_viable")):
            with self.subTest(stage=stage):
                await self.prepare()
                self.steps[stage][-1] = lambda _, status=status: {
                    "route": status, "reason": "Controlled negative judgment.",
                    "finding_verdicts": [{
                        "finding_id": self.finding_id(), "route": status,
                        "reason": "Controlled negative judgment.",
                    }],
                }
                failed, session, _ = await self.drive()
                self.assertFalse(failed)
                self.assertEqual(self.rows()["Controlled fixture branch"]["status"], status)
                self.assertEqual(self.routes(session)[f"{stage}_classifier"], "__DEFAULT__")
                self.assertNotIn("reproducer", self.requests)
                self.assertNotIn("patcher", self.requests)
                self.assertNotIn("calibrator", self.requests)
                report = json.loads(read_artifact(
                    self.ctx.db_path, artifact_type="report", run_id=self.ctx.run_id,
                ))
                self.assertEqual(report["recommendations"], [])

    async def test_claimed_reproduction_without_guest_evidence_cannot_enter_patcher(self):
        for mode in ("stdout", "wrong_nonce", "setup_error"):
            with self.subTest(mode=mode):
                await self.prepare(reproduction=mode)
                failed, session, _ = await self.drive()
                self.assertFalse(failed)
                self.assertNotIn("patcher", self.requests)
                self.assertFalse(self.ctx.sandbox_executed)
                self.assertEqual(self.rows()["Controlled fixture branch"]["status"], "static_confirmed")
                self.assertEqual(self.routes(session)["repro_classifier"], "__DEFAULT__")
                response = self.responses(session, "run_sandbox_with_evidence")[0].response
                self.assertIn('"evidence_present": false', json.dumps(response))
                self.assertEqual(self.patch_attempts, [])
                self.assertTrue(self.requests["calibrator"])
                self.assertTrue(self.requests["reporter"])

    async def test_failed_or_unapplied_patch_cannot_self_certify(self):
        for outcome, expected in (
            ("bypass", "VERIFICATION_FAILED"),
            ("setup_error", "VERIFICATION_INCOMPLETE"),
            ("no_patch", "VERIFICATION_INCOMPLETE"),
            ("failed_apply", "VERIFICATION_INCOMPLETE"),
        ):
            with self.subTest(outcome=outcome):
                await self.prepare(outcome=outcome)
                _failed, session, _ = await self.drive()
                row = self.rows()["Controlled fixture branch"]
                self.assertEqual(row["patch_status"], expected)
                self.assertEqual(row["status"], "dynamic_confirmed")
                self.assertIn(expected, json.dumps(self.responses(session, "record_patch")[0].response))
                self.assertEqual(self.source.read_text(encoding="utf-8"), _SOURCE)

    async def test_streamed_workflow_preserves_tool_results_and_usage(self):
        await self.prepare()
        with mock.patch.dict(os.environ, {"MANTIS_LLM_STREAM": "1"}):
            failed, session, budget = await self.drive()
        self.assertFalse(failed)
        self.assertEqual(self.rows()["Controlled fixture branch"]["patch_status"], "VERIFIED_SECURE")
        self.assertEqual(len(self.responses(session, "run_sandbox_with_evidence")), 2)
        self.assertEqual(budget.accumulated_tokens, len(self.sessions) * 120)
        self.assertTrue(all(request.closed for request in self.sessions))

    async def test_shared_tool_schema_does_not_authorize_reviewer_to_report(self):
        await self.prepare(forbidden=True)
        _failed, session, _ = await self.drive()
        reviewer = self.requests["reviewer"][0]
        self.assertIn("report_findings", [tool.name for tool in reviewer.options["tools"]["definitions"]])
        responses = self.responses(session, "report_findings")
        self.assertEqual(len(responses), 2)
        self.assertIn("not permitted", json.dumps(responses[1].response).lower())
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()["Controlled fixture branch"]["patch_status"], "VERIFIED_SECURE")

    async def test_sqlite_resume_keeps_findings_and_rehydrates_only_completed_evidence(self):
        await self.prepare()
        session_db = str(Path(self.ctx.db_path).with_name("sessions.db"))
        sessions = mantis_main._PatientSqliteSessionService(db_path=session_db)
        with self.assertRaises(BudgetExceededError):
            await self.drive(sessions, max_calls=10)
        primary_id = self.finding_id()
        self.assertEqual(self.rows()["Controlled fixture branch"]["status"], "dynamic_confirmed")
        completed_calls = len(self.sessions)
        old_context = self.ctx
        self.ctx = RunContext(
            jail_dir=old_context.jail_dir, target_file=old_context.target_file,
            path_root=old_context.path_root, db_path=old_context.db_path, run_id=old_context.run_id,
            sandbox=old_context.sandbox, enable_memory=False, enable_context_cache=False,
            enable_narrative_report=True, model=f"copilot/{_MODEL}",
        )
        mantis_main._rehydrate_campaign_resume_state(
            self.ctx, self.ctx.db_path, self.ctx.run_id, self.ctx.target_file,
        )
        self.assertTrue(self.ctx.finding_evidence[str(primary_id)]["reproduced"])
        self.assertFalse(self.ctx.finding_evidence[str(primary_id)]["reattacked"])
        sessions = mantis_main._PatientSqliteSessionService(db_path=session_db)
        failed, session, budget = await self.drive(sessions)
        self.assertFalse(failed)
        self.assertTrue(self.ctx.resumed_mid_invocation)
        self.assertEqual(self.ctx.pre_pause_tokens, completed_calls * 120)
        self.assertEqual(budget.accumulated_tokens, (len(self.sessions) - completed_calls) * 120)
        self.assertEqual(self.finding_id(), primary_id)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()["Controlled fixture branch"]["status"], "patch_verified")
        self.assertEqual(len(self.responses(session, "report_findings")), 1)
        self.assertEqual(len(self.requests["researcher"]), 2)

    @unittest.skipUnless(
        os.environ.get("MANTIS_COPILOT_WORKFLOW_SANDBOX") == "1",
        "Real networkless microVM fixture execution is opt-in; inference remains mocked.",
    )
    async def test_real_microsandbox_fixture_patch_and_reattack(self):
        await self.prepare(real_sandbox=True)
        failed, session, _ = await self.drive()
        self.assertFalse(failed)
        evidence = self.responses(session, "run_sandbox_with_evidence")
        self.assertIn('"evidence_present": true', json.dumps(evidence[0].response))
        self.assertIn('"evidence_present": false', json.dumps(evidence[1].response))
        self.assertEqual(self.rows()["Controlled fixture branch"]["patch_status"], "VERIFIED_SECURE")
        guest_source = await self.ctx.sandbox.read_file(Path("/workspace/app.py"))
        self.assertIn(b"if False:", guest_source)
        self.assertEqual(self.source.read_text(encoding="utf-8"), _SOURCE)

    @unittest.skipUnless(
        os.environ.get("MANTIS_COPILOT_WORKFLOW_SANDBOX") == "1",
        "Real networkless microVM fixture execution is opt-in; inference remains mocked.",
    )
    async def test_real_microsandbox_bypass_overrides_model_claim(self):
        await self.prepare(real_sandbox=True)
        ineffective_diff = _DIFF.replace("+    if False:", '+    if value.startswith("fixture-"):')
        self.steps["patcher"][0] = ("apply_patch", {"diff_content": ineffective_diff})
        self.steps["patcher"][2] = lambda session: (
            "record_patch", {**self.patch_record(session)[1], "patch_diff": ineffective_diff},
        )
        failed, session, _ = await self.drive()
        self.assertFalse(failed)
        evidence = self.responses(session, "run_sandbox_with_evidence")
        self.assertTrue(all(
            '"evidence_present": true' in json.dumps(response.response) for response in evidence
        ))
        self.assertEqual(len(evidence), 2)
        row = self.rows()["Controlled fixture branch"]
        self.assertEqual(row["patch_status"], "VERIFICATION_FAILED")
        self.assertEqual(row["status"], "dynamic_confirmed")
        self.assertEqual(row["patch_diff"], ineffective_diff)
        self.assertEqual(self.source.read_text(encoding="utf-8"), _SOURCE)


if __name__ == "__main__":
    unittest.main()
