import os
import subprocess

import pytest

from sdlc import test_runner


def test_timeout_cleans_up_restricted_container(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if args[1] == "wait":
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(test_runner.subprocess, "run", run)
    result = test_runner.run_tests({"test_example.py": "pass"}, timeout=1)
    assert result["status"] == "timeout" and not result["passed"]
    command = calls[0]
    assert {"--network=none", "--pull=never", "--cap-drop=ALL", "--read-only",
            "--security-opt=no-new-privileges", "--user=65534:65534"} <= set(command)
    assert any(item.startswith("type=bind,") and item.endswith(",readonly") for item in command)
    name = command[command.index("--name") + 1]
    assert calls[-1] == ["docker", "rm", "-f", name]


@pytest.mark.skipif(os.getenv("SDLC_TEST_DOCKER") != "1", reason="opt-in Docker integration test")
def test_real_container_runs_offline_mock_delivery(tmp_path):
    from sdlc import engineering
    from sdlc.config import Settings
    from sdlc.validation import GenerateRequest
    from sdlc.workbench import Workbench
    from sdlc.workbench_api import GitHubRequest, StageRequest

    bench = Workbench(Settings(data_dir=tmp_path, llm_provider="mock"))
    try:
        project = bench.create("Intake demo")["id"]
        brd = tmp_path / "library.md"
        brd.write_text("# Library\n\nFR-1: The application must list available library books.", encoding="utf-8")
        bench.coordinator(project).ingest_file(brd)
        snapshot = bench.generate(project, GenerateRequest(mode="document", max_stories=1))
        run = snapshot["run"]["run_id"]
        for kind in ("requirements", "stories"):
            for item in snapshot["run"][kind]:
                bench.decide(project, run, kind, item["id"], "approved", snapshot["revision"], "Teacher", "")
        workflow = engineering.get(bench, project, run)
        for stage in engineering.STAGES:
            actions = ("generate", "execute", "approve") if stage == "tests" else ("generate", "approve")
            for action in actions:
                workflow = engineering.operate(bench, project, run, StageRequest(
                    stage=stage, action=action, revision=workflow["revision"]), "Teacher")
                if action == "execute":
                    result = workflow["stages"]["tests"]["result"]
                    assert result["passed"], result
        final = engineering.publish(bench, project, run, GitHubRequest(
            mode="mock", revision=workflow["revision"]), "Teacher")
        assert final["publications"][0]["checks"] == "passed"
    finally:
        bench.executor.shutdown(wait=True)


@pytest.mark.skipif(os.getenv("SDLC_TEST_DOCKER") != "1", reason="opt-in Docker integration test")
def test_real_container_reports_failed_assertions():
    result = test_runner.run_tests({"test_example.py": (
        "import unittest\n\n"
        "class Example(unittest.TestCase):\n"
        "    def test_failure(self):\n"
        "        self.assertEqual(1, 2)\n"
    )})
    assert result["status"] == "failed" and result["exit_code"] == 1, result
    assert "AssertionError: 1 != 2" in result["output"]
