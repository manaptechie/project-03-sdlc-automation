"""Jira Cloud connector (REST v3). Written to the public API docs; test against a sandbox project first."""
import os

import requests

from .base import Connector
from ..config import integration_setting


def _adf(text: str) -> dict:
    return {"type": "doc", "version": 1, "content": [{"type": "paragraph", "content": [{"type": "text", "text": text}]}]}


class JiraConnector(Connector):
    name = "jira"

    def __init__(self):
        self.base = integration_setting("JIRA_BASE_URL").rstrip("/")
        self.auth = (os.environ["JIRA_EMAIL"], os.environ["JIRA_API_TOKEN"])
        self.project = integration_setting("JIRA_PROJECT_KEY")

    def push_stories(self, run):
        out = []
        for s in run.stories:
            desc = (f"As a {s.as_a}, I want {s.i_want}, so that {s.so_that}.\n\nAcceptance criteria:\n"
                    + "\n".join(f"- {c}" for c in s.acceptance_criteria)
                    + "\n\nSources: " + ", ".join(run.citations.get(c, {}).get("doc", c) for c in s.sources))
            r = requests.post(f"{self.base}/rest/api/3/issue", auth=self.auth, timeout=30, json={"fields": {
                "project": {"key": self.project}, "summary": s.title, "issuetype": {"name": "Story"},
                "description": _adf(desc + "\nRequirement IDs: " + ", ".join(s.requirement_ids)),
                "labels": ["sdlc-" + run.run_id + "-" + s.id.lower()]}})
            r.raise_for_status()
            out.append({"id": s.id, "key": r.json()["key"]})
        return out

    def push_test_cases(self, run):
        raise NotImplementedError("Push test cases to TestRail (or a Jira test-management plugin such as Xray).")
