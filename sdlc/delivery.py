"""Project-local incident management."""
import time
from typing import Literal
from uuid import uuid4

from pydantic import Field

from .models import ValidatedModel
from .persistence import read_json, write_json


class Incident(ValidatedModel):
    title: str = Field(min_length=1, max_length=200)
    details: str = Field(min_length=1, max_length=4000)
    severity: Literal["SEV1", "SEV2", "SEV3"]


class IncidentUpdate(ValidatedModel):
    status: Literal["investigating", "mitigated", "resolved"]
    note: str = Field(min_length=1, max_length=4000)


def incidents(bench, project, actor=None, data=None, incident_id=None):
    with bench.project_lock(project):
        path = bench.path(project) / "incidents.json"
        items = read_json(path) if path.exists() else []
        if data is None:
            return items
        now = time.time()
        if incident_id is None:
            items.insert(0, {**data.model_dump(), "id": uuid4().hex, "status": "open",
                             "history": [{"actor": actor, "at": now, "status": "open", "note": data.details}]})
        else:
            item = next((item for item in items if item["id"] == incident_id), None)
            if item is None:
                raise FileNotFoundError("Incident not found")
            stages = ("open", "investigating", "mitigated", "resolved")
            if stages.index(data.status) <= stages.index(item["status"]):
                raise ValueError("Select a later incident status")
            item["status"] = data.status
            item["history"].append({"actor": actor, "at": now, **data.model_dump()})
        write_json(path, items)
        return items
