"""Request limits shared by API, CLI and retrieval entry points."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import Requirement, Text

Query = Annotated[Text, Field(max_length=4000)]
Limit = Annotated[int, Field(strict=True, ge=1, le=50)]
StoryLimit = Annotated[int, Field(strict=True, ge=1, le=20)]
Rounds = Annotated[int, Field(strict=True, ge=0, le=4)]
DocType = Literal["BRD", "PRD", "Test", "Other"]


Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Positive = Annotated[int, Field(strict=True, ge=1)]
RetrievalMode = Literal["hybrid", "vector", "keyword"]


class FilterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc: Text | None = None
    doc_type: DocType | None = None
    doc_id: Text | None = None
    section: Text | None = None
    page: Positive | None = None
    sheet: Text | None = None
    version: Positive | None = None
    requirement_ref: Text | None = None


class SearchRequest(FilterRequest):
    query: Query
    k: Limit = 5
    mode: RetrievalMode | None = None
    min_score: Score | None = None
    rerank: Annotated[bool, Field(strict=True)] | None = None
    include_neighbors: Annotated[bool, Field(strict=True)] = False
    token_budget: Annotated[int, Field(strict=True, ge=1, le=128000)] | None = None


class ProcessingRequest(FilterRequest):
    query: Query | None = None
    mode: Literal["query", "document"] = "query"
    k: Limit = 8
    retrieval_mode: RetrievalMode | None = None
    min_score: Score | None = None
    rerank: Annotated[bool, Field(strict=True)] | None = None
    include_neighbors: Annotated[bool, Field(strict=True)] = False
    token_budget: Annotated[int, Field(strict=True, ge=1, le=128000)] | None = None

    @model_validator(mode="after")
    def validate_scope(self):
        if self.mode == "query" and self.query is None:
            raise ValueError("Query mode requires a nonblank query")
        if self.mode == "document" and self.query is not None:
            raise ValueError("Document mode processes all selected chunks; omit query")
        return self


def metadata_filters(request):
    filters = {key: getattr(request, key) for key in ("doc", "doc_type", "doc_id", "section", "page", "sheet", "version")
               if getattr(request, key, None) is not None}
    if getattr(request, "requirement_ref", None):
        filters["source_requirement_ids"] = request.requirement_ref
    return filters


def retrieval_options(request):
    mode = request.mode if isinstance(request, SearchRequest) else request.retrieval_mode
    return {key: value for key, value in {"mode": mode, "min_score": request.min_score, "rerank": request.rerank,
            "include_neighbors": request.include_neighbors, "token_budget": request.token_budget}.items() if value is not None}


class GenerateRequest(ProcessingRequest):
    max_stories: StoryLimit = 8
    max_refine_rounds: Rounds = 2


class RequirementRequest(ProcessingRequest):
    mode: Literal["query", "document"] = "document"
    analyze: Annotated[bool, Field(strict=True)] = True


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirements: list[Requirement] = Field(min_length=1)

    @field_validator("requirements")
    @classmethod
    def unique_requirement_ids(cls, values):
        if len({r.id for r in values}) != len(values):
            raise ValueError("Analysis requires unique requirement ids")
        return values
