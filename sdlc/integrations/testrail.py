"""TestRail connector (API v2 add_case)."""
import os

import requests

from .base import Connector
from ..config import integration_setting


class TestRailConnector(Connector):
    __test__ = False
    name = "testrail"

    def __init__(self):
        self.base = integration_setting("TESTRAIL_BASE_URL").rstrip("/")
        self.auth = (os.environ["TESTRAIL_USER"], os.environ["TESTRAIL_API_KEY"])
        self.section = integration_setting("TESTRAIL_SECTION_ID")

    def push_stories(self, run):
        raise NotImplementedError("Stories live in Jira; use JiraConnector.")

    def push_test_cases(self, run):
        out = []
        for c in run.test_cases:
            body = {"title": c.title, "custom_preconds": c.preconditions,
                    "custom_steps": "\n".join(f"{i}. {s}" for i, s in enumerate(c.steps, 1)),
                    "custom_expected": c.expected, "refs": ",".join([c.story_id] + c.requirement_ids)}
            r = requests.post(f"{self.base}/index.php?/api/v2/add_case/{self.section}", auth=self.auth, json=body, timeout=30)
            r.raise_for_status()
            out.append({"id": c.id, "key": f"C{r.json()['id']}"})
        return out
