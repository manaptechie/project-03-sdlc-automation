"""Thin project routes; business rules stay in Workbench."""
import logging
import shutil
import tempfile
from pathlib import Path
from threading import RLock
from typing import Literal

from fastapi import APIRouter, Depends, File, UploadFile, Form, HTTPException
from fastapi.responses import PlainTextResponse, Response
from pydantic import Field

from .agents.base import LLMResponseError
from .auth import require_user
from . import delivery, engineering
from .integrations.factory import IntegrationConfigError
from .models import RequirementAnalysisReport, RunResult, Text, ValidatedModel
from .persistence import write_json
from .validation import AnalyzeRequest, GenerateRequest, RequirementRequest, SearchRequest, metadata_filters, retrieval_options
from .workbench import Workbench

router = APIRouter(prefix="/projects", tags=["workbench"])
_services, _lock = {}, RLock()
logger = logging.getLogger(__name__)


def service():
    from .api import coord
    key = str(coord.s.data_dir.resolve())
    with _lock:
        if key not in _services:
            _services[key] = Workbench(coord.s)
        return _services[key]


def invoke(action):
    try:
        return action()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))
    except IntegrationConfigError as error:
        raise HTTPException(400, str(error))
    except ValueError as error:
        raise HTTPException(409, str(error))
    except LLMResponseError as error:
        raise HTTPException(502, str(error))


class ProjectReq(ValidatedModel):
    name: Text


class DecisionReq(ValidatedModel):
    kind: Literal["requirements", "stories", "test_cases"]
    artifact_id: Text
    decision: Literal["approved", "rejected", "draft"]
    revision: int = Field(strict=True, ge=1)
    actor: Text
    comment: str = ""


class EditReq(ValidatedModel):
    payload: dict
    revision: int = Field(strict=True, ge=1)
    actor: Text
    comment: str = ""


class RegenerateReq(ValidatedModel):
    requirement_ids: list[Text] = Field(default_factory=list)
    story_ids: list[Text] = Field(default_factory=list)
    test_case_ids: list[Text] = Field(default_factory=list)
    actor: Text


class PublishReq(ValidatedModel):
    target: Literal["jira", "testrail"]
    mode: Literal["mock", "real"] | None = None


class SettingsReq(ValidatedModel):
    integration_mode: Literal["mock", "real"]


class ReconcileReq(ValidatedModel):
    key: Text
    external_id: Text | None = None
    confirmed_absent: bool = False
    actor: Text


def _save_upload(file):
    if not file.filename or Path(file.filename).name != file.filename or "\\" in file.filename:
        raise ValueError("Use a plain filename")
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as stream:
        path = Path(stream.name)
        try:
            shutil.copyfileobj(file.file, stream)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return path


@router.get("")
def projects():
    return service().projects()


@router.post("")
def create(req: ProjectReq):
    return invoke(lambda: service().create(req.name))


@router.get("/{project}/settings")
def settings(project: str):
    return invoke(lambda: service().read(service().path(project) / "project.json"))


@router.put("/{project}/settings")
def update_settings(project: str, req: SettingsReq):
    def update():
        bench = service()
        with bench.project_lock(project):
            path = bench.path(project) / "project.json"
            data = bench.read(path)
            data["settings"] = req.model_dump()
            write_json(path, data)
            return data
    return invoke(update)


@router.get("/{project}/documents")
def documents(project: str):
    return invoke(lambda: service().coordinator(project).store.docs())


@router.post("/{project}/documents")
def upload(project: str, file: UploadFile = File(...), doc_type: str = Form("BRD"),
           ocr: bool | None = Form(None)):
    def ingest():
        if doc_type not in {"BRD", "PRD", "Test", "Other"}:
            raise ValueError("Invalid document type")
        with service().project_lock(project):
            path = _save_upload(file)
            try:
                count = service().coordinator(project).ingest_file(path, doc_type, file.filename, ocr=ocr)
                return {"chunks": count, "documents": service().coordinator(project).store.docs()}
            finally:
                path.unlink(missing_ok=True)
    return invoke(ingest)


@router.post("/{project}/documents/jobs", status_code=202)
def upload_job(project: str, file: UploadFile = File(...), doc_type: str = Form("BRD"),
               ocr: bool | None = Form(None)):
    def submit():
        if doc_type not in {"BRD", "PRD", "Test", "Other"}:
            raise ValueError("Invalid document type")
        path = _save_upload(file)
        try:
            logger.info("Document upload received: %s", file.filename)
            return service().ingest_job(project, path, doc_type, file.filename, ocr)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return invoke(submit)


@router.delete("/{project}/documents/{name}")
def delete_document(project: str, name: str):
    def delete():
        with service().project_lock(project):
            return {"removed_chunks": service().coordinator(project).store.delete_doc(name)}
    return invoke(delete)


@router.post("/{project}/jobs")
def submit(project: str, req: GenerateRequest):
    return invoke(lambda: service().job(project, req))


@router.get("/{project}/jobs")
def jobs(project: str):
    return invoke(lambda: [service().read(p) for p in service().path(project).glob("jobs/*.json")])


@router.get("/{project}/runs")
def runs(project: str):
    return invoke(lambda: service().runs(project))


@router.get("/{project}/runs/{run}")
def state(project: str, run: str):
    return invoke(lambda: service().state(project, run))


@router.get("/{project}/runs/{run}/impact")
def impact(project: str, run: str):
    return invoke(lambda: service().impact(project, service().state(project, run)))


@router.get("/{project}/runs/{run}/export/{kind}", response_class=PlainTextResponse)
def export(project: str, run: str, kind: str):
    from .api import format_artifact_csv

    return invoke(lambda: format_artifact_csv(RunResult.model_validate(service().state(project, run)["run"]), kind))


@router.post("/{project}/runs/{run}/decisions")
def decision(project: str, run: str, req: DecisionReq):
    return invoke(lambda: service().decide(project, run, req.kind, req.artifact_id, req.decision, req.revision, req.actor, req.comment))


@router.put("/{project}/runs/{run}/artifacts/{kind}/{artifact}")
def edit(project: str, run: str, kind: str, artifact: str, req: EditReq):
    return invoke(lambda: service().update(project, run, kind, artifact, req.payload, req.revision, req.actor, req.comment))


@router.post("/{project}/runs/{run}/review")
def review(project: str, run: str):
    return invoke(lambda: service().review(project, run))


@router.post("/{project}/runs/{run}/regenerate")
def regenerate(project: str, run: str, req: RegenerateReq):
    return invoke(lambda: service().regenerate(project, run, req.requirement_ids, req.story_ids, req.actor, req.test_case_ids))


@router.post("/{project}/runs/{run}/publish")
def publish(project: str, run: str, req: PublishReq):
    def perform():
        bench = service()
        config = bench.read(bench.path(project) / "project.json")
        return bench.publish(project, run, req.target, req.mode or config["settings"]["integration_mode"])
    return invoke(perform)


@router.post("/{project}/runs/{run}/publications/reconcile")
def reconcile(project: str, run: str, req: ReconcileReq):
    return invoke(lambda: service().reconcile(project, run, req.key, req.external_id, req.actor, req.confirmed_absent))


@router.patch("/{project}")
def rename_project(project: str, req: ProjectReq):
    return invoke(lambda: service().rename(project, req.name))


@router.delete("/{project}")
def delete_project(project: str):
    return invoke(lambda: service().delete(project))


@router.get("/{project}/documents/{name}/versions")
def versions(project: str, name: str):
    return invoke(lambda: service().coordinator(project).store.versions(name))


@router.get("/{project}/sources/{chunk_id}")
def source(project: str, chunk_id: str):
    def get():
        chunk = service().coordinator(project).store.get_chunk(chunk_id)
        if chunk is None:
            raise FileNotFoundError("Source not found")
        return {"chunk_id": chunk.id, "text": chunk.text, "metadata": chunk.metadata}
    return invoke(get)


@router.post("/{project}/search")
def search(project: str, req: SearchRequest):
    return invoke(lambda: [{"text": h.chunk.text, "score": h.score, "scores": h.scores,
                           "is_neighbor": h.is_neighbor, **h.ref}
                           for h in service().coordinator(project).retriever.retrieve(
                               req.query, req.k, metadata_filters(req), **retrieval_options(req))])


@router.post("/{project}/requirements/extract")
def extract(project: str, req: RequirementRequest):
    return invoke(lambda: service().coordinator(project).extract_requirements(
        req.query, req.k, metadata_filters(req), req.mode, req.analyze, retrieval_options(req)))


@router.post("/{project}/requirements/analyze", response_model=RequirementAnalysisReport)
def analyze(project: str, req: AnalyzeRequest):
    return invoke(lambda: service().coordinator(project).analyze_requirements(req.requirements))


class FeedbackReq(ValidatedModel):
    text: Text


@router.post("/{project}/feedback")
def feedback(project: str, req: FeedbackReq):
    def remember():
        with service().project_lock(project):
            service().coordinator(project).long.remember(req.text, kind="review_feedback")
            return {"stored": True}
    return invoke(remember)


class StageRequest(ValidatedModel):
    stage: engineering.Stage
    action: Literal["generate", "edit", "approve", "reject", "execute"]
    revision: int = Field(ge=0)
    artifact: dict | None = None


class GitHubRequest(ValidatedModel):
    revision: int = Field(ge=0)
    mode: Literal["mock", "real"]


@router.get("/{project}/runs/{run}/delivery")
def get_delivery(project: str, run: str):
    return invoke(lambda: engineering.get(service(), project, run))


@router.get("/{project}/runs/{run}/delivery/code.zip", response_class=Response)
def download_delivery_code(project: str, run: str):
    content = invoke(lambda: engineering.code_zip(service(), project, run))
    return Response(content, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="generated-code-{run}.zip"',
        "Cache-Control": "no-store",
    })


@router.post("/{project}/runs/{run}/delivery")
def update_delivery(project: str, run: str, req: StageRequest, user=Depends(require_user)):
    return invoke(lambda: engineering.operate(service(), project, run, req, user["sub"]))


@router.post("/{project}/runs/{run}/delivery/pull-request")
def publish_delivery(project: str, run: str, req: GitHubRequest, user=Depends(require_user)):
    return invoke(lambda: engineering.publish(service(), project, run, req, user["sub"]))


@router.get("/{project}/incidents")
def list_incidents(project: str):
    return invoke(lambda: delivery.incidents(service(), project))


@router.post("/{project}/incidents", status_code=201)
def create_incident(project: str, req: delivery.Incident, user=Depends(require_user)):
    return invoke(lambda: delivery.incidents(service(), project, user["sub"], req))


@router.patch("/{project}/incidents/{incident_id}")
def update_incident(project: str, incident_id: str, req: delivery.IncidentUpdate, user=Depends(require_user)):
    return invoke(lambda: delivery.incidents(service(), project, user["sub"], req, incident_id))
