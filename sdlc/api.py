"""FastAPI backend. Run: uvicorn sdlc.api:app --reload"""
import json
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Path as PathParam, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .auth import require_user, router as auth_router
from .agents.base import LLMResponseError
from .agents.coordinator import Coordinator
from .ingestion.chunking import document_id
from .integrations.base import to_csv
from .integrations.factory import get_connector
from .models import RequirementAnalysisReport, RequirementReport, Text
from .validation import (AnalyzeRequest, DocType, GenerateRequest, Limit, RequirementRequest, SearchRequest,
                         metadata_filters, retrieval_options)

app = FastAPI(title="AI SDLC Automation", version="1.0")
app.include_router(auth_router)
protected = APIRouter(dependencies=[Depends(require_user)])
coord = Coordinator()


SearchReq = SearchRequest
GenerateReq = GenerateRequest
RunId = Annotated[str, PathParam(pattern=r"^(?:[a-f0-9]{8}|[a-f0-9]{32})$")]


class PushReq(BaseModel):
    run_id: Annotated[str, Field(pattern=r"^(?:[a-f0-9]{8}|[a-f0-9]{32})$")]
    target: Literal["mock", "jira", "testrail"] = "mock"  # mock | jira | testrail


class EvaluateReq(BaseModel):
    k: Limit = 3
    mode: Literal["all", "hybrid", "vector", "keyword"] = "all"


class FeedbackReq(BaseModel):
    text: Text


AnalyzeReq = AnalyzeRequest


@app.get("/health")
def health():
    return {"status": "ok", "llm": coord.s.llm_provider, "embeddings": coord.s.embedding_backend,
            "embedding_signature": coord.embedder.signature, "retrieval_mode": coord.s.retrieval_mode,
            "reranker": coord.s.reranker, "token_backend": coord.s.token_backend,
            "context_token_budget": coord.s.context_token_budget, "ocr_enabled": coord.s.ocr_enabled}


@protected.post("/documents")
def upload(file: UploadFile = File(...), doc_type: DocType = Form("BRD"), ocr: bool | None = Form(None)):
    if not file.filename or not file.filename.strip():
        raise HTTPException(400, "A document filename is required")
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
    try:
        n = coord.ingest_file(tmp.name, doc_type, name=file.filename, ocr=ocr)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return {"doc": file.filename, "doc_type": doc_type, "chunks": n,
            "doc_id": document_id(file.filename), "details": coord.store.docs().get(file.filename, {})}


@protected.get("/documents")
def list_docs():
    return coord.store.docs()


@protected.delete("/documents/{name}")
def delete_doc(name: str):
    return {"removed_chunks": coord.store.delete_doc(name)}


@protected.get("/documents/{name}/versions")
def document_versions(name: str):
    versions = coord.store.versions(name)
    if not versions:
        raise HTTPException(404, "document not found")
    return versions


@protected.get("/sources/{chunk_id}")
def get_source(chunk_id: str):
    chunk = coord.store.get_chunk(chunk_id)
    if chunk is None:
        raise HTTPException(404, "source chunk not found")
    return {"chunk_id": chunk.id, "text": chunk.text, "metadata": chunk.metadata}


@protected.post("/search")
def search(req: SearchReq):
    try:
        hits = coord.retriever.retrieve(req.query, k=req.k, filters=metadata_filters(req), **retrieval_options(req))
        return [{"score": round(hit.score, 6), "scores": hit.scores, "is_neighbor": hit.is_neighbor,
                 "text": hit.chunk.text, **hit.ref} for hit in hits]
    except ValueError as error:
        raise HTTPException(422, str(error))


@protected.post("/retrieval/evaluate")
def evaluate_retrieval(req: EvaluateReq):
    from .rag.evaluation import evaluate_fixture
    try:
        return evaluate_fixture(coord.s, req.k, req.mode)
    except ValueError as error:
        raise HTTPException(422, str(error))


@protected.post("/requirements/extract", response_model=RequirementReport)
def extract_requirements(req: RequirementRequest):
    filters = metadata_filters(req)
    try:
        return coord.extract_requirements(req.query, req.k, filters, req.mode, req.analyze, retrieval_options(req))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except LLMResponseError as e:
        raise HTTPException(502, str(e))


@protected.post("/requirements/analyze", response_model=RequirementAnalysisReport)
def analyze_requirements(req: AnalyzeReq):
    try:
        return coord.analyze_requirements(req.requirements)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except LLMResponseError as e:
        raise HTTPException(502, str(e))


@protected.post("/generate")
def generate(req: GenerateReq):
    try:
        filters = metadata_filters(req)
        return coord.run(req.query, req.max_stories, req.k, filters, req.max_refine_rounds, mode=req.mode,
                         retrieval_options=retrieval_options(req))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except LLMResponseError as e:
        raise HTTPException(502, str(e))


@protected.get("/runs/{run_id}")
def get_run(run_id: RunId):
    try:
        return coord.load_run(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "run not found")


@protected.get("/runs/{run_id}/export/{kind}", response_class=PlainTextResponse)
def export_csv(run_id: RunId, kind: str):
    return format_artifact_csv(get_run(run_id), kind)


def format_artifact_csv(run, kind: str):
    if kind == "stories":
        rows = [{**s.model_dump(), "acceptance_criteria": " | ".join(s.acceptance_criteria), "sources": ",".join(s.sources),
                 "requirement_ids": ",".join(s.requirement_ids), "criterion_ids": ",".join(s.criterion_ids),
                 "criterion_requirement_ids": json.dumps(s.criterion_requirement_ids)} for s in run.stories]
    elif kind == "test_cases":
        rows = [{**c.model_dump(), "steps": " > ".join(c.steps), "covers": ",".join(map(str, c.covers)), "sources": ",".join(c.sources),
                 "requirement_ids": ",".join(c.requirement_ids), "criterion_ids": ",".join(c.criterion_ids)} for c in run.test_cases]
    elif kind == "requirements":
        rows = [r.model_dump() | {"sources": json.dumps([s.model_dump() for s in r.sources])} for r in run.requirements]
    elif kind == "findings":
        rows = [f.model_dump() | {"requirement_ids": ",".join(f.requirement_ids)} for f in run.findings]
    elif kind == "traceability":
        rows = [{key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()}
                for row in run.requirement_coverage.get("traceability", [])]
    else:
        raise HTTPException(400, "kind must be stories|test_cases|requirements|findings|traceability")
    return to_csv(rows)


@protected.post("/push")
def push(req: PushReq):
    raise HTTPException(409, "Direct publishing is disabled. Use project artifact review and approved publishing.")


@protected.post("/feedback")
def feedback(req: FeedbackReq):
    coord.long.remember(req.text, kind="feedback")
    return {"stored": True}


from .workbench_api import router as workbench_router
protected.include_router(workbench_router)
app.include_router(protected)

from fastapi.staticfiles import StaticFiles
_frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def _frontend_file(name: str) -> FileResponse:
    path = _frontend / name
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="The React frontend build is missing. Build it with: "
            "cd frontend; npm.cmd run build",
        )
    return FileResponse(path)


@app.get("/", include_in_schema=False)
def frontend_root():
    return _frontend_file("index.html")


@app.get("/favicon.svg", include_in_schema=False)
def frontend_favicon():
    return _frontend_file("favicon.svg")


if _frontend.is_dir():
    app.mount("/workbench", StaticFiles(directory=_frontend, html=True), name="workbench")
else:
    @app.get("/workbench", include_in_schema=False)
    @app.get("/workbench/{path:path}", include_in_schema=False)
    def missing_frontend_build(path: str = ""):
        return _frontend_file("index.html")
