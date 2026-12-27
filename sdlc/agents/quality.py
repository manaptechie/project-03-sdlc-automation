"""A separate model-assisted semantic review; mock judgments never claim verification."""
import json

from pydantic import Field
from ..models import ValidatedModel, Text
from ..coverage import validated_test_mappings
from .base import BaseAgent, LLMResponseError
from .prompts import REVIEW_PROMPT

MANUAL_REVIEW = "AI review could not check every criterion. Inspect the artifacts manually or retry the review."


class Judgment(ValidatedModel):
    test_id: Text
    verified: bool = Field(strict=True)
    reason: Text


class Judgments(ValidatedModel):
    judgments: list[Judgment]


class QualityReviewAgent(BaseAgent):
    name = "QualityReviewAgent"

    def run(self, run, *, allow_incomplete=False):
        mappings, _ = validated_test_mappings(run.stories, run.test_cases, lexical_check=False)
        rows = []
        mock = self.settings.llm_provider.lower() == "mock"
        incomplete = False
        for story in run.stories:
            for i, criterion in enumerate(story.acceptance_criteria):
                cases = [case for case, owner, index in mappings if owner.id == story.id and index == i]
                criterion_id = story.criterion_ids[i]
                if mock:
                    rows.append(dict(criterion_id=story.criterion_ids[i], status="not_verified", test_ids=[],
                                     reason="Offline mock cannot verify semantic entailment"))
                    continue
                if not cases:
                    rows.append(dict(criterion_id=criterion_id, status="gap", test_ids=[], judgments=[]))
                    continue
                if incomplete:
                    rows.append(dict(criterion_id=criterion_id, status="not_verified", test_ids=[],
                                     reason="AI review stopped after an invalid response"))
                    continue
                requirements = [r.model_dump() for r in run.requirements if r.id in story.criterion_requirement_ids[i]]
                allowed = {case.id for case in cases}
                try:
                    result = self._ask(
                        "semantic_review", REVIEW_PROMPT, json.dumps(requirements, ensure_ascii=False),
                        {"criterion": criterion, "tests": [c.model_dump() for c in cases]}, Judgments,
                        structured=True,
                    )
                except LLMResponseError:
                    if not allow_incomplete:
                        raise
                    result = None
                if result is not None:
                    returned = [judgment.test_id for judgment in result.judgments]
                    if len(set(returned)) != len(returned) or set(returned) != allowed:
                        if not allow_incomplete:
                            raise ValueError("Semantic reviewer returned missing or unsupported test ids")
                        result = None
                if result is None:
                    incomplete = True
                    rows.append(dict(criterion_id=criterion_id, status="not_verified", test_ids=[],
                                     reason="AI review did not return valid judgments"))
                    continue
                verified = [j.test_id for j in result.judgments if j.verified]
                rows.append(dict(criterion_id=criterion_id, status="model_verified" if verified else "gap",
                                 test_ids=verified, judgments=[j.model_dump() for j in result.judgments]))
        grounded = [r.id for r in run.requirements if all(r.text in " ".join(s.evidence.split()) for s in r.sources)]
        method = "mock_unverified" if mock else "model_assisted"
        return dict(method=method if not incomplete else "review_incomplete",
                    criteria=rows, verified_percent=round(100 * sum(r["status"] == "model_verified" for r in rows) / len(rows), 2) if rows else 0,
                    grounded_requirement_ids=grounded, groundedness_percent=round(100 * len(grounded) / len(run.requirements), 2) if run.requirements else 0,
                    limitations="Model-assisted judgments require human review; no software tests are executed",
                    **({"warning": MANUAL_REVIEW} if incomplete else {}))
