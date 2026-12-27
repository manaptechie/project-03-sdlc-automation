"""Project-scoped workbench: JSON review versions, bounded jobs, regeneration and approved publishing.

Single server process. A project lock serializes index/artifact mutations. Remote uncertain outcomes
are never automatically retried. Approval is a workflow decision, not an authentication mechanism.
"""
import hashlib
import json
import logging
import time
import uuid
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import RLock, BoundedSemaphore

from .agents.coordinator import Coordinator
from .agents.quality import QualityReviewAgent
from .agents.user_story import UserStoryAgent
from .agents.test_case import TestCaseAgent
from .agents.requirements import requirement_context
from .coverage import compute_coverage, compute_requirement_coverage
from .integrations.factory import get_connector
from .memory import ShortTermMemory
from .models import RunResult, acceptance_criterion_ids
from .persistence import identifier, write_json, read_json
from .telemetry import current

KINDS = ("requirements", "stories", "test_cases")
ACTIVE_JOB_STATUSES = {"queued", "running"}
INGESTION_STAGES = (
    "uploading", "parsing", "chunking", "embedding_generation",
    "vector_indexing", "bm25_indexing", "completed",
)
logger = logging.getLogger(__name__)


class Workbench:
    def __init__(self, settings):
        self.settings = settings
        self.root = settings.data_dir / "projects"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.locks, self.coordinators, self.futures = {}, {}, {}
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sdlc")
        self.capacity = BoundedSemaphore(8)
        for file in self.root.glob("*/jobs/*.json"):
            job = self.read(file)
            if job["status"] in ACTIVE_JOB_STATUSES:
                job.update(status="interrupted", error="Server stopped; review any saved results before submitting again")
                write_json(file, job)

    @staticmethod
    def read(path):
        return read_json(path)

    def path(self, project):
        path = self.root / identifier(project)
        if path.resolve().parent != self.root.resolve():
            raise ValueError("Project path escaped storage root")
        if not (path / "project.json").exists():
            raise FileNotFoundError("Project not found")
        return path

    def project_lock(self, project):
        with self.lock:
            return self.locks.setdefault(project, RLock())

    def create(self, name):
        project = uuid.uuid4().hex
        data = dict(id=project, name=name, created=time.time(), settings={"integration_mode": "mock"})
        write_json(self.root / project / "project.json", data)
        return data

    def projects(self):
        return [self.read(path) for path in sorted(self.root.glob("*/project.json"))]

    def coordinator(self, project):
        if project in self.coordinators:
            return self.coordinators[project]
        with self.project_lock(project):
            if project not in self.coordinators:
                self.coordinators[project] = Coordinator(replace(self.settings, data_dir=self.path(project) / "workspace"))
            return self.coordinators[project]

    def rename(self, project, name):
        with self.project_lock(project):
            file = self.path(project) / "project.json"
            data = self.read(file)
            data["name"] = name
            write_json(file, data)
            return data

    def delete(self, project):
        with self.project_lock(project):
            folder = self.path(project)
            if any(self.read(p)["status"] in ACTIVE_JOB_STATUSES for p in folder.glob("jobs/*.json")):
                raise ValueError("Wait for active jobs before deleting a project")
            if folder.resolve().parent != self.root.resolve() or folder.is_symlink():
                raise ValueError("Unsafe project deletion path")
            import shutil
            shutil.rmtree(folder)
            self.coordinators.pop(project, None)
            return {"deleted": project}

    def state_path(self, project, run):
        return self.path(project) / "artifacts" / (identifier(run) + ".json")

    def state(self, project, run):
        return self.read(self.state_path(project, run))

    def save(self, project, state):
        write_json(self.state_path(project, state["run"]["run_id"]), state)

    def runs(self, project):
        return sorted([dict(run_id=s["run"]["run_id"], query=s["run"]["query"], revision=s["revision"],
                     created=s["created"]) for s in (self.read(p) for p in self.path(project).glob("artifacts/*.json"))], key=lambda row: row["created"])

    def generate(self, project, request, progress=lambda stage: None):
        with self.project_lock(project):
            metrics = []
            token = current.set(metrics)
            started = time.perf_counter()
            try:
                progress("extracting requirements, generating and refining artifacts")
                from .validation import metadata_filters, retrieval_options
                coordinator = self.coordinator(project)
                run = coordinator.run(request.query, request.max_stories, request.k,
                    metadata_filters(request), request.max_refine_rounds, request.mode, retrieval_options(request))
                progress("quality review")
                review = QualityReviewAgent(coordinator.llm, ShortTermMemory(), coordinator.long).run(
                    run, allow_incomplete=True,
                )
                state = dict(run=run.model_dump(), revision=1, created=time.time(), approvals={}, versions={}, history=[],
                             semantic_review=review, publications=[], metrics=dict(calls=metrics, token_counts="estimated", provider=self.settings.llm_provider, prompt_version="2",
                             latency_seconds=round(time.perf_counter() - started, 3)))
                for kind in KINDS:
                    for artifact in state["run"][kind]:
                        state["versions"][kind + ":" + artifact["id"]] = 1
                self.save(project, state)
                progress("completed")
                return state
            finally:
                current.reset(token)

    def job(self, project, request):
        with self.project_lock(project):
            if not self.coordinator(project).store.docs():
                raise ValueError("Upload a document to this project before generating a workflow.")
            return self._submit_job(project, request)

    def _submit_job(self, project, request):
        return self._submit_background_job(
            project,
            "generation",
            lambda progress: self.generate(
                project, request,
                lambda stage: progress(stage, 85 if stage == "quality review" else 40),
            ),
            lambda state, elapsed: {"run_id": state["run"]["run_id"]},
        )

    def ingest_job(self, project, path, doc_type, name, ocr=None):
        self.path(project)
        path = Path(path)

        def ingest(progress):
            with self.project_lock(project):
                coordinator = self.coordinator(project)
                chunks = coordinator.ingest_file(
                    path, doc_type, name, ocr,
                    progress=lambda stage: progress(stage, self._ingestion_progress(stage)),
                )
                details = coordinator.store.docs().get(name)
                indexing = coordinator.store.indexing_status(name)
                if not details or any(status != "ready" for status in indexing.values()):
                    raise RuntimeError("Document ingestion finished without a complete retrieval index")
                signature = coordinator.embedder.signature
                return {
                    "document": name,
                    "doc_type": doc_type,
                    "version": details["version"],
                    "chunks": chunks,
                    "embedding_model": signature.get("model", signature.get("backend", "unknown")),
                    "embedding_dimensions": signature["dimensions"],
                    "indexing": indexing,
                    "metadata": details,
                }

        return self._submit_background_job(
            project,
            "ingestion",
            ingest,
            lambda result, elapsed: {
                "result": result | {"processing_time_seconds": elapsed},
            },
            cleanup=lambda: path.unlink(missing_ok=True),
            document=name,
            doc_type=doc_type,
        )

    @staticmethod
    def _ingestion_progress(stage):
        return round(100 * INGESTION_STAGES.index(stage) / (len(INGESTION_STAGES) - 1))

    def _submit_background_job(self, project, kind, work, completion, cleanup=None,
                               document=None, doc_type=None):
        self.path(project)
        if not self.capacity.acquire(blocking=False):
            raise ValueError("Job queue is full; retry later")
        job_id = uuid.uuid4().hex
        path = self.path(project) / "jobs" / (job_id + ".json")
        now = time.time()
        data = dict(id=job_id, kind=kind, status="queued", stage="queued", progress=0, created=now)
        if kind == "ingestion":
            data.update(
                document=document,
                doc_type=doc_type,
                events=[dict(stage="uploading", status="completed", at=now, elapsed_seconds=0)],
            )
            logger.info("Document ingestion stage uploading: %s", document)
        try:
            write_json(path, data)
        except BaseException:
            self.capacity.release()
            raise

        def execute():
            started = time.perf_counter()
            try:
                data.update(status="running", started_at=time.time())
                if kind == "generation":
                    data.update(stage="starting", progress=10)
                write_json(path, data)

                def progress(stage, value):
                    now = time.time()
                    if kind == "ingestion":
                        for event in data["events"]:
                            if event["status"] == "running":
                                event.update(status="completed", completed_at=now)
                        event_status = "completed" if stage == "completed" else "running"
                        data["events"].append(dict(
                            stage=stage,
                            status=event_status,
                            at=now,
                            elapsed_seconds=round(time.perf_counter() - started, 3),
                        ))
                    data.update(
                        stage=stage,
                        progress=value,
                        updated=now,
                        elapsed_seconds=round(time.perf_counter() - started, 3),
                    )
                    write_json(path, data)

                result = work(progress)
                elapsed = round(time.perf_counter() - started, 3)
                data.update(status="completed", stage="completed", progress=100, elapsed_seconds=elapsed)
                data.update(completion(result, elapsed))
            except Exception as error:
                elapsed = round(time.perf_counter() - started, 3)
                failed_stage = data.get("stage", "starting")
                if kind == "ingestion":
                    now = time.time()
                    failed_event = False
                    for event in data["events"]:
                        if event["status"] == "running":
                            event.update(status="failed", completed_at=now)
                            failed_event = True
                    if not failed_event:
                        if data["events"] and data["events"][-1]["stage"] == failed_stage:
                            data["events"][-1].update(status="failed", completed_at=now)
                        else:
                            data["events"].append(dict(stage=failed_stage, status="failed", at=now))
                    logger.exception("Document ingestion failed during %s: %s", failed_stage, document)
                data.update(
                    status="failed",
                    stage="failed",
                    failed_stage=failed_stage,
                    error=type(error).__name__ + ": " + str(error)[:500],
                    elapsed_seconds=elapsed,
                )
            finally:
                try:
                    write_json(path, data)
                finally:
                    try:
                        if cleanup:
                            cleanup()
                    except OSError:
                        logger.exception("Could not remove temporary ingestion upload: %s", document)
                    finally:
                        self.capacity.release()

        try:
            self.futures[job_id] = self.executor.submit(execute)
        except BaseException:
            try:
                if cleanup:
                    cleanup()
            finally:
                self.capacity.release()
            raise
        return deepcopy(data)

    def impact(self, project, state):
        docs = self.coordinator(project).store.docs()
        changed = []
        for req in state["run"]["requirements"]:
            if any(s["doc"] not in docs or s.get("version") != docs[s["doc"]]["version"] for s in req["sources"]):
                changed.append(req["id"])
        stories = [s["id"] for s in state["run"]["stories"] if set(s["requirement_ids"]).intersection(changed)]
        cases = [c["id"] for c in state["run"]["test_cases"] if c["story_id"] in stories]
        return dict(requirement_ids=changed, story_ids=stories, test_case_ids=cases,
                    note="Changed or deleted source versions invalidate downstream approval; re-extract changed requirements in a new run")

    def update(self, project, run_id, kind, artifact_id, payload, expected_revision, actor, comment):
        if kind not in KINDS:
            raise ValueError("Unsupported artifact kind")
        with self.project_lock(project):
            state = self.state(project, run_id)
            if state["revision"] != expected_revision:
                raise ValueError("Revision conflict; reload before editing")
            old_run = state["run"]
            candidate = deepcopy(old_run)
            artifact = next((a for a in candidate[kind] if a["id"] == artifact_id), None)
            if artifact is None:
                raise FileNotFoundError("Artifact not found")
            if payload.get("id", artifact_id) != artifact_id:
                raise ValueError("Artifact identity cannot change")
            # Sources/identities remain server-controlled; original text stays in history.
            if "sources" in payload and payload["sources"] != artifact["sources"]:
                raise ValueError("Source citations cannot be edited")
            artifact.update(payload)
            if kind == "stories":
                previous = next(a for a in old_run[kind] if a["id"] == artifact_id)
                if len(artifact["acceptance_criteria"]) != len(artifact.get("criterion_ids", [])):
                    artifact["criterion_ids"] = acceptance_criterion_ids(artifact_id, len(artifact["acceptance_criteria"]))
                    artifact["criterion_requirement_ids"] = [artifact["requirement_ids"][:] for _ in artifact["acceptance_criteria"]]
                if artifact["acceptance_criteria"] != previous["acceptance_criteria"] or artifact.get("criterion_requirement_ids") != previous.get("criterion_requirement_ids"):
                    candidate["test_cases"] = [c for c in candidate["test_cases"] if c["story_id"] != artifact_id]
            checked = RunResult.model_validate(candidate)
            requirements = {r.id for r in checked.requirements}
            stories = {s.id: s for s in checked.stories}
            if any(not s.requirement_ids or not set(s.requirement_ids).issubset(requirements) for s in checked.stories):
                raise ValueError("Unknown requirement reference")
            if any(c.story_id not in stories or any(i >= len(stories[c.story_id].acceptance_criteria) for i in c.covers) for c in checked.test_cases):
                raise ValueError("Invalid test/story mapping")
            for case in checked.test_cases:
                owner = stories[case.story_id]
                expected = {rid for i in case.covers for rid in owner.criterion_requirement_ids[i]}
                if set(case.requirement_ids) != expected or set(case.criterion_ids) != {owner.criterion_ids[i] for i in case.covers}:
                    raise ValueError("Test traceability must match its acceptance criteria")
            state["history"].append(dict(action="edit", actor=actor, comment=comment, time=time.time(),
                                          revision=state["revision"], previous_run=old_run))
            state["run"] = checked.model_dump()
            self.invalidate(state)
            self.save(project, state)
            return state

    @staticmethod
    def invalidate(state):
        state["revision"] += 1
        state["approvals"] = {}
        state["semantic_review"] = {"method": "stale", "criteria": [], "verified_percent": 0}
        run = RunResult.model_validate(state["run"])
        run.coverage = compute_coverage(run.stories, run.test_cases)
        run.requirement_coverage = compute_requirement_coverage(run.requirements, run.stories, run.test_cases)
        state["run"] = run.model_dump()
        for kind in KINDS:
            for artifact in state["run"][kind]:
                key = kind + ":" + artifact["id"]
                state["versions"][key] = state["versions"].get(key, 0) + 1

    def decide(self, project, run_id, kind, artifact_id, decision, revision, actor, comment):
        with self.project_lock(project):
            state = self.state(project, run_id)
            if state["revision"] != revision:
                raise ValueError("Revision conflict")
            key = kind + ":" + artifact_id
            if key not in state["versions"]:
                raise FileNotFoundError("Artifact not found")
            impact = self.impact(project, state)
            if decision == "approved":
                if any(artifact_id in ids for ids in (impact["requirement_ids"], impact["story_ids"], impact["test_case_ids"])):
                    raise ValueError("Source changed; regenerate before approving")
                if kind == "stories" and not all(self._is_approved(state, "requirements", item["id"])
                                                for item in state["run"]["requirements"]):
                    raise ValueError("Approve the run's requirements before approving stories")
            event = dict(action=decision, artifact=key, actor=actor, comment=comment, revision=revision,
                         version=state["versions"][key], time=time.time())
            state["approvals"][key] = event
            state["history"].append(event)
            self.save(project, state)
            return state

    def review(self, project, run_id):
        with self.project_lock(project):
            state = self.state(project, run_id)
            coord = self.coordinator(project)
            state["semantic_review"] = QualityReviewAgent(coord.llm, ShortTermMemory(), coord.long).run(
                RunResult(**state["run"]), allow_incomplete=True,
            )
            self.save(project, state)
            return state

    def regenerate(self, project, run_id, requirement_ids, story_ids, actor, test_case_ids=None):
        with self.project_lock(project):
            state = self.state(project, run_id)
            run = RunResult(**state["run"])
            requirement_ids, story_ids, test_case_ids = set(requirement_ids), set(story_ids), set(test_case_ids or ())
            if not requirement_ids and not story_ids and not test_case_ids:
                raise ValueError("Select regeneration targets")
            if test_case_ids - {c.id for c in run.test_cases}:
                raise ValueError("Unknown test case target")
            if requirement_ids - {r.id for r in run.requirements} or story_ids - {s.id for s in run.stories}:
                raise ValueError("Unknown regeneration target")
            coord = self.coordinator(project)
            before = run.model_dump()
            # Missing stories only: preserve all existing narrative/criteria and ids.
            covered = {rid for s in run.stories for rid in s.requirement_ids}
            for req in run.requirements:
                if req.id in requirement_ids and req.id not in covered:
                    context, labels = requirement_context([req])
                    start = max([int(s.id.split("-")[-1]) for s in run.stories if s.id.split("-")[-1].isdigit()] or [0]) + 1
                    run.stories.extend(UserStoryAgent(coord.llm, ShortTermMemory(), coord.long).run(
                        context, labels, 1, run.query, [req], start))
            case_stories = {c.story_id for c in run.test_cases if c.id in test_case_ids}
            requirement_stories = {s.id for s in run.stories if requirement_ids.intersection(s.requirement_ids)}
            targets = case_stories | story_ids | requirement_stories
            by_req = {r.id: r for r in run.requirements}
            for story in run.stories:
                if story.id not in targets:
                    continue
                story_requirements = [by_req[rid] for rid in story.requirement_ids]
                context, labels = requirement_context(story_requirements)
                if story.id in story_ids:
                    replacements = UserStoryAgent(coord.llm, ShortTermMemory(), coord.long).run(context, labels, 1, run.query,
                        story_requirements)
                    if not replacements or set(replacements[0].requirement_ids) != set(story.requirement_ids):
                        raise ValueError("Regenerated story must preserve its original requirement associations")
                    replacement = replacements[0]
                    replacement.id = story.id
                    replacement.criterion_ids = acceptance_criterion_ids(story.id, len(replacement.acceptance_criteria))
                    run.stories = [replacement if s.id == story.id else s for s in run.stories]
                    story = replacement
                generated = TestCaseAgent(coord.llm, ShortTermMemory(), coord.long).run([story], context)
                if story.id not in story_ids and story.id not in requirement_stories:
                    indexes = {i for c in run.test_cases if c.id in test_case_ids and c.story_id == story.id
                               for i in c.covers}
                    generated = [c for c in generated if set(c.covers).issubset(indexes)]
                    run.test_cases = [c for c in run.test_cases if not (c.id in test_case_ids and c.story_id == story.id)]
                else:
                    run.test_cases = [c for c in run.test_cases if c.story_id != story.id]
                used = {c.id for c in run.test_cases}
                n = 1
                for case in generated:
                    while f"TC-{n:03d}" in used:
                        n += 1
                    case.id = f"TC-{n:03d}"
                    n += 1
                    run.test_cases.append(case)
            state["history"].append(dict(action="regenerate", actor=actor, time=time.time(), previous_run=before))
            state["run"] = run.model_dump()
            self.invalidate(state)
            self.save(project, state)
            return state

    def publish(self, project, run_id, target, mode):
        if target not in {"jira", "testrail"} or mode not in {"mock", "real"}:
            raise ValueError("Unsupported integration target or mode")
        with self.project_lock(project):
            state = self.state(project, run_id)
            run = RunResult(**state["run"])
            if self.impact(project, state)["requirement_ids"]:
                raise ValueError("Source changes require a new reviewed run before publishing")
            kind = "stories" if target == "jira" else "test_cases"
            selected = self._approved_artifacts(state, run, kind)
            if not selected:
                raise ValueError("No approved artifacts to publish")
            mock_kind = "mock_jira" if target == "jira" else "mock_testrail"
            connector = get_connector(mock_kind if mode == "mock" else target, self.coordinator(project).s)
            destination = f"mock:{target}"
            if mode == "real":
                # Use the same destination snapshot as the outgoing request, never credentials.
                scope = connector.project if target == "jira" else connector.section
                destination = json.dumps([connector.base, scope])
            ledger = list(state["publications"])
            current_path = self.state_path(project, run_id)
            for path in self.path(project).glob("artifacts/*.json"):
                if path != current_path:
                    ledger.extend(self.read(path)["publications"])
            latest = {p["key"]: p for p in ledger if p["status"] != "failed"}
            unresolved = {p["key"] for p in ledger if p["status"] in {"pending", "uncertain"}}
            results = []
            for artifact in selected:
                key = self._publication_key(target, mode, kind, artifact, destination)
                if mode == "real":
                    legacy = self._publication_key(target, mode, kind, artifact, f"real:{target}")
                    if legacy in unresolved:
                        raise ValueError("Reconcile the earlier publication with unknown destination first")
                old = latest.get(key)
                if old:
                    if old["status"] != "published":
                        raise ValueError("Uncertain publication requires reconciliation; automatic retry is blocked")
                    results.append(old)
                    continue
                record = dict(key=key, artifact_id=artifact.id, target=target, mode=mode, status="pending", time=time.time())
                state["publications"].append(record)
                latest[key] = record
                self.save(project, state)  # intent is durable BEFORE the remote call
                try:
                    subset = run.model_copy(update={kind: [artifact]})
                    response = connector.push_stories(subset) if kind == "stories" else connector.push_test_cases(subset)
                    record.update(status="published", external_id=response[0]["key"])
                except Exception as error:
                    if mode == "mock":
                        record.update(status="failed", error=type(error).__name__)
                        self.save(project, state)
                        raise ValueError("Local mock publication failed; inspect the local export directory") from error
                    record.update(status="uncertain", error=type(error).__name__)
                    self.save(project, state)
                    raise ValueError("Publication outcome uncertain; inspect remote system and reconcile") from error
                self.save(project, state)
                results.append(record)
            return results

    @staticmethod
    def _is_approved(state, kind, artifact_id):
        key = f"{kind}:{artifact_id}"
        record = state["approvals"].get(key, {})
        return record.get("action") == "approved" and record.get("version") == state["versions"].get(key)

    def _approved_artifacts(self, state, run, kind):
        selected = []
        for artifact in getattr(run, kind):
            if not self._is_approved(state, kind, artifact.id):
                continue
            dependencies = [("requirements", rid) for rid in artifact.requirement_ids]
            if kind == "test_cases":
                dependencies.append(("stories", artifact.story_id))
            if not all(self._is_approved(state, dep_kind, dep_id) for dep_kind, dep_id in dependencies):
                raise ValueError("Approve upstream requirements and stories first")
            selected.append(artifact)
        return selected

    @staticmethod
    def _publication_key(target, mode, kind, artifact, destination):
        fingerprint = hashlib.sha256(json.dumps(artifact.model_dump(), sort_keys=True).encode()).hexdigest()
        suffix = hashlib.sha256(destination.encode()).hexdigest()[:12]
        return f"{mode}:{target}:{kind}:{artifact.id}:{fingerprint}:{suffix}"

    def reconcile(self, project, run_id, key, external_id, actor, confirmed_absent=False):
        with self.project_lock(project):
            state = self.state(project, run_id)
            record = next((p for p in reversed(state["publications"])
                           if p["key"] == key and p["status"] in {"pending", "uncertain"}), None)
            if record is None:
                raise ValueError("No pending/uncertain publication")
            if not external_id and not confirmed_absent:
                raise ValueError("Provide the verified external id or explicitly confirm remote absence")
            record.update(status="published" if external_id else "failed", external_id=external_id, reconciled_by=actor)
            state["history"].append(dict(action="reconcile", actor=actor, publication=key, external_id=external_id, time=time.time()))
            self.save(project, state)
            return state
