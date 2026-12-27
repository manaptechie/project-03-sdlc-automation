import json
import time
from copy import deepcopy

import pytest

from sdlc.workbench import Workbench
from sdlc.validation import GenerateRequest
from sdlc.agents.quality import QualityReviewAgent
from sdlc.memory import ShortTermMemory


@pytest.fixture
def bench(coord):
    value = Workbench(coord.s)
    project = value.create("Classroom")['id']
    value.coordinator(project).ingest_file("sample_docs/sample_brd.md")
    yield value, project
    value.executor.shutdown(wait=True)


def generate(bench, count=2):
    value, project = bench
    return value.generate(project, GenerateRequest(mode="document", max_stories=count))


def approve_all(bench, state):
    value, project = bench
    for kind in ("requirements", "stories", "test_cases"):
        for artifact in state["run"][kind]:
            value.decide(project, state["run"]["run_id"], kind, artifact["id"], "approved", state["revision"], "Teacher", "Reviewed")


def test_offline_complete_review_publish_and_persistence(bench):
    value, project = bench
    state = generate(bench)
    run = state['run']['run_id']
    assert state['metrics']['calls'] and state['metrics']['latency_seconds'] > 0
    assert state['semantic_review']['method'] == 'mock_unverified'
    assert all(c['status'] == 'not_verified' for c in state['semantic_review']['criteria'])
    assert state['run']['requirement_coverage']['traceability']
    with pytest.raises(ValueError, match='approved'):
        value.publish(project, run, 'jira', 'mock')
    approve_all(bench, state)
    first = value.publish(project, run, 'jira', 'mock')
    assert len(first) == 2 and all(p['external_id'].startswith('MOCK-') for p in first)
    assert value.publish(project, run, 'jira', 'mock') == first
    cases = value.publish(project, run, 'testrail', 'mock')
    assert cases and len({p['external_id'] for p in cases}) == len(cases)
    exports = value.coordinator(project).s.data_dir / 'exports'
    assert len(list((exports / 'jira').glob('MOCK-JIRA-*.json'))) == len(first)
    assert len(list((exports / 'testrail').glob('MOCK-TR-*.json'))) == len(cases)
    assert value.state(project, run)['history']
    assert value.state(project, run)['publications'] == first + cases


def test_project_isolation_and_path_validation(bench):
    value, project = bench
    other = value.create('Other')['id']
    assert value.coordinator(other).store.docs() == {}
    state = generate(bench)
    with pytest.raises(FileNotFoundError):
        value.state(other, state['run']['run_id'])
    with pytest.raises(ValueError):
        value.path('../escape')


def test_edit_versions_invalidate_approvals_and_stale_tests(bench):
    value, project = bench
    state = generate(bench)
    approve_all(bench, state)
    story = state['run']['stories'][0]
    edited = value.update(project, state['run']['run_id'], 'stories', story['id'],
                         {'acceptance_criteria': ['Given a customer, when they login, then login succeeds']}, 1, 'Teacher', 'Clarified')
    assert edited['revision'] == 2 and not edited['approvals']
    assert not any(c['story_id'] == story['id'] for c in edited['run']['test_cases'])
    assert edited['history'][-1]['previous_run'] == state['run']
    assert edited['semantic_review']['method'] == 'stale'
    with pytest.raises(ValueError, match='Revision conflict'):
        value.update(project, state['run']['run_id'], 'stories', story['id'], {'title': 'Lost edit'}, 1, 'Other', '')


def test_source_changes_block_approval_and_publishing(bench):
    value, project = bench
    state = generate(bench)
    approve_all(bench, state)
    value.coordinator(project).ingest_file('sample_docs/sample_brd.md')
    impact = value.impact(project, state)
    assert impact['requirement_ids'] and impact['story_ids'] and impact['test_case_ids']
    with pytest.raises(ValueError, match='Source'):
        value.publish(project, state['run']['run_id'], 'jira', 'mock')
    with pytest.raises(ValueError, match='Source'):
        value.decide(project, state['run']['run_id'], 'stories', state['run']['stories'][0]['id'], 'approved', 1, 'Teacher', '')


def test_targeted_regeneration_preserves_unrelated_stories(bench):
    value, project = bench
    state = generate(bench)
    original = deepcopy(state['run']['stories'])
    result = value.regenerate(project, state['run']['run_id'], [], [original[0]['id']], 'Teacher')
    assert result['run']['stories'] == original
    assert len({c['id'] for c in result['run']['test_cases']}) == len(result['run']['test_cases'])
    missing = result['run']['requirement_coverage']['requirements_without_stories'][0]
    regenerated = value.regenerate(project, state['run']['run_id'], [missing], [], 'Teacher')
    assert len(regenerated['run']['stories']) == 3
    assert regenerated['run']['stories'][:2] == original


def test_publication_uncertainty_blocks_retry_until_reconciled(bench, monkeypatch):
    value, project = bench
    state = generate(bench, 1)
    approve_all(bench, state)
    calls = []
    class Connector:
        base = "https://example.invalid"
        project = "PROJ"

        def push_stories(self, run):
            calls.append(True)
            raise TimeoutError('May have created remote issue')
    monkeypatch.setattr('sdlc.workbench.get_connector', lambda *args: Connector())
    for _ in range(2):
        with pytest.raises(ValueError):
            value.publish(project, state['run']['run_id'], 'jira', 'real')
    assert len(calls) == 1
    saved = value.state(project, state['run']['run_id'])
    key = saved['publications'][0]['key']
    value.reconcile(project, state['run']['run_id'], key, 'PROJ-42', 'Teacher')
    assert value.publish(project, state['run']['run_id'], 'jira', 'real')[0]['external_id'] == 'PROJ-42'


def test_background_job_records_completion_and_failures(bench):
    value, project = bench
    job = value.job(project, GenerateRequest(mode='document', max_stories=1))
    value.futures[job['id']].result(timeout=20)
    path = value.path(project) / 'jobs' / (job['id']+'.json')
    for _ in range(500):
        saved = value.read(path)
        if saved['status'] in {'completed','failed'}:
            break
        time.sleep(.02)
    assert saved['status'] == 'completed' and saved['progress'] == 100 and saved['run_id']


def test_semantic_reviewer_uses_original_requirements_and_rejects_unknown_ids(bench):
    value, project = bench
    state = generate(bench, 1)
    from sdlc.models import RunResult
    run = RunResult(**state['run'])
    coord = value.coordinator(project)
    coord.s.llm_provider = 'openai'
    class Model:
        def complete(self, system, prompt, **kwargs):
            assert run.requirements[0].text in prompt
            return json.dumps({'judgments':[{'test_id':'unknown','verified':True,'reason':'fiction'}]})
    agent = QualityReviewAgent(Model(), ShortTermMemory(), coord.long)
    with pytest.raises(ValueError, match='unsupported'):
        agent.run(run)


def test_invalid_ai_review_saves_job_snapshot_and_allows_retry(bench, monkeypatch):
    value, project = bench
    coordinator = value.coordinator(project)
    monkeypatch.setattr(coordinator.s, "llm_provider", "openai")
    generate_artifact = coordinator.llm.complete
    review_succeeds = False
    review_calls = 0

    def complete(system, prompt, **kwargs):
        nonlocal review_calls
        if not prompt.startswith("TASK: semantic_review"):
            return generate_artifact(system, prompt, **kwargs)
        review_calls += 1
        payload = json.JSONDecoder().raw_decode(prompt.split("INPUT_JSON:", 1)[1].lstrip())[0]
        judgments = [{"test_id": test["id"], "verified": True} for test in payload["tests"]]
        if review_succeeds:
            for judgment in judgments:
                judgment["reason"] = "Expected result supports the acceptance criterion."
        return json.dumps({"judgments": judgments})

    monkeypatch.setattr(coordinator.llm, "complete", complete)
    job = value.job(project, GenerateRequest(mode="document", max_stories=1))
    value.futures[job["id"]].result(timeout=20)
    saved_job = value.read(value.path(project) / "jobs" / (job["id"] + ".json"))
    assert saved_job["status"] == "completed", saved_job
    run_id = saved_job["run_id"]
    snapshot = value.state(project, run_id)
    assert snapshot["run"]["stories"] and snapshot["run"]["test_cases"]
    review = snapshot["semantic_review"]
    assert review["method"] == "review_incomplete"
    assert review["warning"] and review["verified_percent"] == 0
    assert all(row["status"] != "model_verified" and not row["test_ids"] for row in review["criteria"])
    assert review_calls == 2
    assert not snapshot["approvals"]

    review_succeeds = True
    retried = value.review(project, run_id)
    assert retried["semantic_review"]["method"] == "model_assisted"
    assert retried["semantic_review"]["verified_percent"] > 0
    assert retried["run"] == snapshot["run"]
    assert retried["revision"] == snapshot["revision"]
    assert not retried["approvals"]


def test_openai_quality_review_requests_strict_schema():
    from types import SimpleNamespace

    from sdlc.agents.quality import Judgments
    from sdlc.llm import OpenAILLM

    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content='{"judgments":[]}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    llm = OpenAILLM.__new__(OpenAILLM)
    llm.model = "gpt-4o"
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.complete("Review", "Return JSON", schema=Judgments) == '{"judgments":[]}'
    response_format = sent["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    required = response_format["json_schema"]["schema"]["$defs"]["Judgment"]["required"]
    assert set(required) == {"test_id", "verified", "reason"}


def test_empty_project_rejects_generation_before_queuing(client):
    project = client.post("/projects", json={"name": "Empty project"}).json()["id"]
    base = f"/projects/{project}/jobs"
    response = client.post(base, json={"mode": "document"})
    assert response.status_code == 409
    assert "Upload a document" in response.json()["detail"]
    assert client.get(base).json() == []


def test_real_jira_rest_contract_with_mocked_transport(bench, monkeypatch):
    value, project = bench
    state = generate(bench, 1)
    approve_all(bench, state)
    for key, item in {'JIRA_BASE_URL':'https://example.invalid','JIRA_EMAIL':'teacher@example.invalid',
                      'JIRA_API_TOKEN':'fixture','JIRA_PROJECT_KEY':'SDLC'}.items():
        monkeypatch.setenv(key,item)
    def post(url, **kwargs):
        assert url.endswith('/rest/api/3/issue')
        assert kwargs['json']['fields']['issuetype']['name'] == 'Story'
        assert kwargs['json']['fields']['description']['type'] == 'doc'
        return type('Response', (), {'raise_for_status':lambda self:None, 'json':lambda self:{'key':'SDLC-1'}})()
    monkeypatch.setattr('requests.post', post)
    assert value.publish(project, state['run']['run_id'], 'jira', 'real')[0]['external_id'] == 'SDLC-1'


def test_real_testrail_rest_contract_with_mocked_transport(bench, monkeypatch):
    value, project = bench
    state = generate(bench, 1)
    approve_all(bench, state)
    for key,item in {'TESTRAIL_BASE_URL':'https://example.invalid','TESTRAIL_USER':'teacher', 'TESTRAIL_API_KEY':'fixture'}.items():
        monkeypatch.setenv(key,item)
    def post(url, **kwargs):
        assert '/api/v2/add_case/' in url and 'REQ-' in kwargs['json']['refs']
        assert kwargs['json']['custom_steps']
        return type('Response', (), {'raise_for_status':lambda self:None, 'json':lambda self:{'id':123}})()
    monkeypatch.setattr('requests.post',post)
    assert value.publish(project,state['run']['run_id'],'testrail','real')[0]['external_id'] == 'C123'


@pytest.mark.parametrize("target,scope", [("jira", "JIRA_PROJECT_KEY"), ("testrail", "TESTRAIL_SECTION_ID")])
def test_publication_identity_tracks_remote_destination(bench, monkeypatch, target, scope):
    value, project = bench
    state = generate(bench, 1)
    approve_all(bench, state)
    base = target.upper() + "_BASE_URL"
    for name in ("JIRA_EMAIL", "JIRA_API_TOKEN", "TESTRAIL_USER", "TESTRAIL_API_KEY"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv(base, "https://one.invalid/")
    monkeypatch.setenv(scope, "1")
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return type("Response", (), {"raise_for_status": lambda self: None,
                                     "json": lambda self: {"id": len(calls), "key": str(len(calls))}})()

    monkeypatch.setattr("requests.post", post)

    def publish():
        return value.publish(project, state["run"]["run_id"], target, "real")

    first = publish()
    count = len(calls)
    assert count > 0
    monkeypatch.setenv(base, "https://one.invalid")
    assert publish() == first and len(calls) == count
    monkeypatch.setenv(scope, "2")
    second = publish()
    assert second != first and len(calls) == 2 * count
    monkeypatch.setenv(base, "https://two.invalid")
    assert publish() != second and len(calls) == 3 * count
    monkeypatch.setenv(base, "https://one.invalid")
    monkeypatch.setenv(scope, "1")
    assert publish() == first and len(calls) == 3 * count


def test_legacy_uncertain_publication_blocks_until_confirmed_absent(bench, monkeypatch):
    import hashlib

    value, project = bench
    state = generate(bench, 1)
    approve_all(bench, state)
    run = state["run"]["run_id"]
    for name in ("JIRA_EMAIL", "JIRA_API_TOKEN", "JIRA_PROJECT_KEY"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv("JIRA_BASE_URL", "https://one.invalid")

    def timeout(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr("requests.post", timeout)
    with pytest.raises(ValueError, match="uncertain"):
        value.publish(project, run, "jira", "real")
    saved = value.state(project, run)
    item = saved["publications"][0]
    legacy = item["key"].rsplit(":", 1)[0] + ":" + hashlib.sha256(b"real:jira").hexdigest()[:12]
    item["key"] = legacy
    value.save(project, saved)
    with pytest.raises(ValueError, match="unknown destination"):
        value.publish(project, run, "jira", "real")
    value.reconcile(project, run, legacy, None, "Teacher", confirmed_absent=True)
    with pytest.raises(ValueError, match="outcome uncertain"):
        value.publish(project, run, "jira", "real")


def test_project_api_workflow(client):
    project = client.post('/projects',json={'name':'API Project'}).json()['id']
    base = '/projects/'+project
    with open('sample_docs/sample_brd.md','rb') as file:
        assert client.post(base+'/documents',files={'file':('brd.md',file)}).status_code == 200
    assert client.get(base+'/documents').json()
    response = client.post(base+'/jobs',json={'mode':'document','max_stories':1})
    assert response.status_code == 200
    for _ in range(500):
        jobs = client.get(base+'/jobs').json()
        if jobs[0]['status'] in {'completed','failed'}:
            break
        time.sleep(.02)
    assert jobs[0]['status'] == 'completed', jobs
    run_id = jobs[0]['run_id']
    state = client.get(base+'/runs/'+run_id).json()
    assert state['run']['requirements']
    assert client.post(base+'/runs/'+run_id+'/publish',json={'target':'jira'}).status_code == 409
    assert client.get(base+'/runs/'+run_id+'/impact').json()['requirement_ids'] == []
    assert client.put(base+'/settings',json={'integration_mode':'mock'}).status_code == 200


def test_delivery_python_files_and_zip_follow_current_stages(client):
    from io import BytesIO
    from zipfile import ZipFile

    from sdlc.workbench_api import service

    workbench = service()
    project = workbench.create("Python export")["id"]
    brd = b"# Library\n\nFR-1: The application must list available library books."
    assert client.post(f"/projects/{project}/documents", files={"file": ("library.md", brd)}).is_success
    state = generate((workbench, project), 1)
    approve_all((workbench, project), state)
    run = state["run"]["run_id"]
    path = f"/projects/{project}/runs/{run}/delivery"
    assert client.get(path + "/code.zip").status_code == 404
    workflow = client.get(path).json()

    def step(stage, action, artifact=None):
        nonlocal workflow
        response = client.post(path, json={
            "revision": workflow["revision"], "stage": stage, "action": action, "artifact": artifact,
        })
        assert response.is_success, response.text
        workflow = response.json()

    folder = workbench.path(project) / "generated_code" / run
    for stage in ("design", "development", "review"):
        step(stage, "generate")
        step(stage, "approve")
    assert "available library books" in (folder / "app.py").read_text(encoding="utf-8")
    assert not (folder / "test_app.py").exists()
    step("tests", "generate")
    response = client.get(path + "/code.zip")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["content-disposition"] == f'attachment; filename="generated-code-{run}.zip"'
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"app.py", "test_app.py"}
        for name in archive.namelist():
            assert archive.read(name) == (folder / name).read_bytes()

    # Opening an existing delivery restores its readable copies.
    (folder / "app.py").unlink()
    assert client.get(path).is_success
    assert (folder / "app.py").is_file()
    assert client.get(path + "/code.zip", headers={"Authorization": "Bearer invalid"}).status_code == 401
    other = workbench.create("Separate project")["id"]
    assert client.get(f"/projects/{other}/runs/{run}/delivery/code.zip").status_code == 404

    extra = folder / "student_notes.py"
    extra.write_text("# Not managed by the export", encoding="utf-8")
    updated = "def main():\n    return 0\n\nif __name__ == '__main__':\n    raise SystemExit(main())\n"
    step("development", "edit", {"files": {"app.py": updated}})
    assert (folder / "app.py").read_bytes() == updated.encode()
    assert not (folder / "test_app.py").exists()
    assert extra.is_file()
    with ZipFile(BytesIO(client.get(path + "/code.zip").content)) as archive:
        assert archive.namelist() == ["app.py"]


def test_delivery_approval_workflow_and_github_modes(bench, monkeypatch):
    from sdlc import engineering
    from sdlc.workbench_api import GitHubRequest, StageRequest

    value, project = bench
    state = generate(bench, 1)
    run = state["run"]["run_id"]

    def current():
        return engineering.get(value, project, run)

    def action(stage, name, artifact=None, revision=None):
        req = StageRequest(stage=stage, action=name, artifact=artifact,
                           revision=current()["revision"] if revision is None else revision)
        return engineering.operate(value, project, run, req, "Teacher")

    def publish(mode):
        req = GitHubRequest(mode=mode, revision=current()["revision"])
        return engineering.publish(value, project, run, req, "Teacher")

    with pytest.raises(ValueError, match="Approve every requirement"):
        action("design", "generate")
    with pytest.raises(ValueError, match="before approving stories"):
        value.decide(project, run, "stories", state["run"]["stories"][0]["id"],
                     "approved", state["revision"], "Teacher", "")
    approve_all(bench, state)
    with pytest.raises(ValueError, match="design stage"):
        action("development", "generate")
    action("design", "generate")
    stale = current()["revision"]
    action("design", "approve")
    with pytest.raises(ValueError, match="Delivery changed"):
        action("development", "generate", revision=stale)
    action("development", "generate")
    assert "+++ new/app.py" in current()["stages"]["development"]["diffs"]["app.py"]
    assert current()["stages"]["development"]["origin"] == "mock"
    with pytest.raises(ValueError, match="flat Python"):
        action("development", "edit", {"files": {"../outside.py": "print(1)"}})
    action("development", "approve")
    action("review", "generate")
    action("review", "reject")
    with pytest.raises(ValueError, match="review stage"):
        action("tests", "generate")
    action("review", "edit", {"findings": ["Reviewed with the classroom"]})
    action("review", "approve")
    action("tests", "generate")
    scripts = current()["stages"]["tests"]
    assert {row["scenario"] for row in scripts["traceability"]} == {"positive", "negative", "edge"}

    monkeypatch.setattr(engineering, "run_tests", lambda files: {
        "passed": False, "status": "timeout", "output": "time limit", "exit_code": None})
    action("tests", "execute")
    assert current()["stages"]["tests"]["result"]["status"] == "timeout"
    with pytest.raises(ValueError, match="successfully"):
        action("tests", "approve")
    monkeypatch.setattr(engineering, "run_tests", lambda files: {
        "passed": True, "status": "passed", "exit_code": 0, "output": "\n".join(
            f"{method} (test_app.SimulationTests.{method}) ... ok"
            for method in {row["test"] for row in scripts["traceability"]})})
    action("tests", "execute")
    with pytest.raises(ValueError, match="tests stage"):
        publish("mock")
    action("tests", "approve")
    first = publish("mock")["publications"]
    assert first[0]["draft"] and not first[0]["merged"]
    assert publish("mock")["publications"] == first
    ledger = value.read(value.path(project) / "github" / "repository.json")
    assert len(ledger["branches"]) == len(ledger["commits"]) == len(ledger["pulls"]) == 1

    calls = []
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/classroom")
    monkeypatch.setenv("GITHUB_BASE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "fixture")
    pull = {"number": 1, "html_url": "https://github.com/example/classroom/pull/1"}
    replies = iter([
        (200, []), (404, None), (200, {"object": {"sha": "parent"}}),
        (200, {"tree": {"sha": "base-tree"}}), (201, {"sha": "new-tree"}),
        (201, {"sha": "commit"}), (201, {}), (201, pull), (200, [pull]),
    ])

    def request(method, url, **kwargs):
        import requests

        calls.append((method, url, kwargs.get("json")))
        status, body = next(replies)
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr("requests.request", request)
    publications = publish("real")["publications"]
    assert publications[-1]["url"] == pull["html_url"]
    assert calls[-1][2]["draft"] is True
    assert "simulated" in calls[-1][2]["body"]
    assert len(calls[4][2]["tree"]) == 2
    assert publish("real")["publications"] == publications and len(calls) == 9
    action("design", "edit", {"architecture": "Updated design",
                               "file_plan": [{"path": "app.py", "purpose": "CLI entry point"}]})
    assert list(current()["stages"]) == ["design"]
    first_id = state["run"]["requirements"][0]["id"]
    value.decide(project, run, "requirements", first_id, "rejected", state["revision"], "Teacher", "Recheck")
    assert not current()["stages"]


def test_live_developer_agent_receives_context_and_returns_source(bench, monkeypatch):
    from sdlc import engineering
    from sdlc.workbench_api import StageRequest

    value, project = bench
    state = generate(bench, 1)
    run = state["run"]["run_id"]
    approve_all(bench, state)
    coordinator = value.coordinator(project)
    monkeypatch.setattr(coordinator.s, "llm_provider", "anthropic")
    prompts = []
    test_requests = 0

    file_plan = [{"path": "app.py", "purpose": "Run the application"},
                 {"path": "accounts.py", "purpose": "Apply the approved account rules"}]

    def complete(system, prompt, max_tokens):
        nonlocal test_requests
        prompts.append(prompt)
        if prompt.startswith("TASK: design"):
            return json.dumps({"architecture": "Implement account rules", "file_plan": file_plan})
        if prompt.startswith("TASK: review"):
            return json.dumps({"findings": []})
        if prompt.startswith("TASK: tests"):
            test_requests += 1
            criteria = state["run"]["stories"][0]["criterion_ids"]
            if test_requests == 1:
                criteria = ["UNKNOWN"]
            names = {"positive": "test_allowed", "negative": "test_not_denied", "edge": "test_result_type"}
            source = "import unittest\nfrom accounts import account_action\nclass AccountTests(unittest.TestCase):\n"
            source += "    def test_allowed(self): self.assertEqual(account_action(), 'allowed')\n"
            source += "    def test_not_denied(self): self.assertNotEqual(account_action(), 'denied')\n"
            source += "    def test_result_type(self): self.assertIsInstance(account_action(), str)\n"
            return json.dumps({"files": [{"path": "test_app.py", "source": source}],
                               "trace": [{"criterion_id": criterion, "scenario": scenario, "test": name}
                                         for criterion in criteria for scenario, name in names.items()]})
        return json.dumps({"files": [
            {"path": "app.py", "source": "from accounts import account_action\ndef main():\n    return account_action()\n"
             "if __name__ == '__main__':\n    raise SystemExit(main())\n"},
            {"path": "accounts.py", "source": "def account_action():\n    return 'allowed'\n"},
        ]})

    monkeypatch.setattr(coordinator.llm, "complete", complete)
    for stage, action in [("design", "generate"), ("design", "approve"), ("development", "generate")]:
        revision = engineering.get(value, project, run)["revision"]
        result = engineering.operate(value, project, run, StageRequest(
            stage=stage, action=action, revision=revision), "Teacher")
    context = json.loads(prompts[-1].split("INPUT_JSON:\n", 1)[1])
    assert "acceptance_criteria" in context["stories"][0] and context["requirements"]
    assert context["upstream_artifacts"]["design"]["file_plan"] == file_plan
    assert "repository" not in context
    files = result["stages"]["development"]["artifact"]["files"]
    assert set(files) == {"app.py", "accounts.py"}
    assert "return 'allowed'" in files["accounts.py"]
    with pytest.raises(ValueError, match="approved architecture file plan"):
        engineering.operate(value, project, run, StageRequest(
            stage="development", action="edit", revision=result["revision"],
            artifact={"files": {"app.py": files["app.py"]}}), "Teacher")
    for stage, action in [("development", "approve"), ("review", "generate"),
                          ("review", "approve"), ("tests", "generate")]:
        result = engineering.operate(value, project, run, StageRequest(
            stage=stage, action=action, revision=result["revision"]), "Teacher")
    test_artifact = result["stages"]["tests"]["artifact"]
    assert "from accounts import account_action" in test_artifact["files"]["test_app.py"]
    assert {row["scenario"] for row in test_artifact["trace"]} == {"positive", "negative", "edge"}
    assert test_requests == 2 and "Unknown IDs: ['UNKNOWN']" in prompts[-1]
    monkeypatch.setattr(engineering, "run_tests", lambda files: {
        "passed": False, "status": "failed", "output": "AssertionError: wrong command output"})
    for action in ("execute", "generate"):
        result = engineering.operate(value, project, run, StageRequest(
            stage="tests", action=action, revision=result["revision"]), "Teacher")
    context = json.loads(prompts[-1].split("INPUT_JSON:\n", 1)[1])
    assert context["previous_test_failure"]["output"] == "AssertionError: wrong command output"


def test_incident_api_records_authenticated_timeline(client):
    project = client.post("/projects", json={"name": "Incident classroom"}).json()["id"]
    path = f"/projects/{project}/incidents"
    response = client.post(path, json={"title": "Export unavailable", "severity": "SEV2", "details": "Observed in staging"})
    assert response.status_code == 201
    incident = response.json()[0]
    updated = client.patch(f"{path}/{incident['id']}", json={"status": "resolved", "note": "Service recovered"})
    assert updated.status_code == 200
    history = client.get(path).json()[0]["history"]
    assert [entry["status"] for entry in history] == ["open", "resolved"]
    assert all(entry["actor"] == "teacher" for entry in history)
    assert client.patch(f"{path}/{incident['id']}", json={"status": "investigating", "note": "Stale update"}).status_code == 409


def test_selected_test_regeneration_preserves_sibling_case(bench):
    value, project = bench
    state = generate(bench,1)
    first, sibling = state['run']['test_cases']
    result = value.regenerate(project, state['run']['run_id'], [], [], 'Teacher', [first['id']])
    assert sibling in result['run']['test_cases']
    assert len(result['run']['test_cases']) == 2


def test_duplicate_publishing_is_blocked_across_runs(bench):
    value, project = bench
    first = generate(bench,1)
    approve_all(bench,first)
    published = value.publish(project,first['run']['run_id'],'jira','mock')
    second = generate(bench,1)
    approve_all(bench,second)
    assert value.publish(project,second['run']['run_id'],'jira','mock') == published


def test_project_rename_delete_and_source_api(client):
    project = client.post('/projects', json={'name':'Temporary'}).json()['id']
    base = '/projects/'+project
    assert client.patch(base, json={'name':'Renamed'}).json()['name'] == 'Renamed'
    with open('sample_docs/sample_brd.md','rb') as file:
        client.post(base+'/documents', files={'file':('brd.md',file)})
    hits = client.post(base+'/search',json={'query':'FR-3','mode':'keyword'}).json()
    assert hits
    assert client.get(base+'/sources/'+hits[0]['chunk_id']).status_code == 200
    assert client.get(base+'/documents/brd.md/versions').json()[0]['version'] == 1
    assert client.post(base+'/requirements/extract',json={'analyze':False}).json()['requirements']
    assert client.delete(base).status_code == 200
    assert client.get(base+'/documents').status_code == 404


def test_invalid_edit_links_do_not_modify_persisted_snapshot(bench):
    value, project = bench
    state = generate(bench,1)
    case = state['run']['test_cases'][0]
    with pytest.raises(ValueError):
        value.update(project,state['run']['run_id'],'test_cases',case['id'],{'requirement_ids':['bad']},1,'Teacher','')
    assert value.state(project,state['run']['run_id']) == state


def test_offline_agent_evaluation_reports_complete_mapped_coverage(coord):
    from sdlc.agent_evaluation import evaluate
    result = evaluate(coord.s)
    assert result['groundedness_percent'] == result['mapped_criterion_coverage'] == 100
    assert result['requirement_coverage']['requirements_with_tests'] == 11
    assert result['semantic_status'] == 'unverified' and result['input_tokens_estimated'] > 0


def test_semantic_review_considers_structural_candidates_without_keyword_overlap(bench):
    value, project = bench
    state = generate(bench,1)
    from sdlc.models import RunResult
    run = RunResult(**state['run'])
    for case in run.test_cases:
        case.steps = ['Enroll person']
        case.expected = 'Enrollment accepted'
    coord = value.coordinator(project)
    coord.s.llm_provider = 'openai'
    class Model:
        def complete(self, system, prompt, **kwargs):
            payload = json.JSONDecoder().raw_decode(prompt.split('INPUT_JSON:',1)[1].lstrip())[0]
            assert payload['tests']
            return json.dumps({'judgments':[{'test_id':c['id'],'verified':False,'reason':'Not demonstrated'} for c in payload['tests']]})
    result = QualityReviewAgent(Model(),ShortTermMemory(),coord.long).run(run)
    assert all(row['status'] == 'gap' for row in result['criteria'])


def test_built_react_client_is_served_from_same_origin(client):
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / 'frontend/dist/index.html').exists():
        pytest.skip('Run npm build to validate built frontend serving')
    import re
    root = client.get('/')
    response = client.get('/workbench/')
    title = '<title>AI SDLC Workbench</title>'
    assert root.status_code == response.status_code == 200
    assert title in root.text and title in response.text
    favicon = client.get('/favicon.svg')
    assert favicon.status_code == 200
    assert 'image/svg+xml' in favicon.headers['content-type']
    assert '<svg' in favicon.text
    assert client.get('/workbench/favicon.svg').status_code == 200
    for asset in re.findall(r'(?:src|href)="(/workbench/assets/[^"]+)"', response.text):
        assert client.get(asset).status_code == 200
    assert client.get('/docs').status_code == 200
    assert client.get('/openapi.json').status_code == 200


def test_frontend_root_reports_missing_build(monkeypatch, tmp_path, client):
    monkeypatch.setattr('sdlc.api._frontend', tmp_path)
    response = client.get('/')
    assert response.status_code == 503
    assert 'frontend build is missing' in response.json()['detail'].lower()
    assert 'npm.cmd run build' in response.json()['detail']


def test_project_feedback_is_isolated(client, coord):
    project = client.post('/projects',json={'name':'Feedback'}).json()['id']
    assert client.post('/projects/'+project+'/feedback',json={'text':'Use measurable response-time criteria'}).json() == {'stored':True}
    from sdlc.workbench_api import service
    assert service().coordinator(project).long.notes[0]['text'] == 'Use measurable response-time criteria'
    assert coord.long.notes == []


def test_mock_quality_never_claims_verification_for_case_variants(bench):
    value, project = bench
    value.coordinator(project).s.llm_provider = 'MOCK'
    state = generate(bench,1)
    assert state['semantic_review']['method'] == 'mock_unverified'
    assert all(row['status']=='not_verified' for row in state['semantic_review']['criteria'])
