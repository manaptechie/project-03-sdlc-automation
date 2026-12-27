from ..models import RefinementResponse, TestCase, UserStory
from .base import BaseAgent
from .test_case import TestCaseAgent

from .prompts import REFINEMENT_INSTR as INSTR

FIXED_STORY_FIELDS = ("acceptance_criteria", "sources", "priority", "requirement_ids",
                      "criterion_ids", "criterion_requirement_ids")


class RefinementAgent(BaseAgent):
    name = "RefinementAgent"

    def run(self, stories: list[UserStory], cases: list[TestCase], uncovered: list[dict], context: str, used_case_ids: set[str] | None = None):
        payload = {"stories": [s.model_dump() for s in stories], "test_cases": [c.model_dump() for c in cases],
                   "uncovered": uncovered}
        data = self._ask("refine", INSTR, context, payload, RefinementResponse,
                         recall_query="review refine quality")
        by_id = {s.id: s for s in stories}
        revisions, rejected, seen = {}, set(), set()
        notes = list(data.notes)
        for proposal in data.stories:
            old = by_id.get(proposal.id)
            if proposal.id in seen:
                rejected.add(proposal.id)
                notes.append(f"Ignored duplicate revision for {proposal.id}.")
            seen.add(proposal.id)
            if old is None:
                notes.append(f"Ignored unknown story {proposal.id}.")
                continue
            if any(getattr(proposal, field) != getattr(old, field) for field in FIXED_STORY_FIELDS):
                rejected.add(proposal.id)
                notes.append(f"Preserved {old.id}: criteria, sources, requirement links and priority cannot change during refinement.")
                continue
            revisions[old.id] = proposal
        # Iterate originals so an incomplete response can never delete or reorder stories.
        revised = [revisions.get(s.id, s) if s.id not in rejected else s for s in stories]
        revised_by_id = {s.id: s for s in revised}
        new_cases = []
        used_ids = {c.id for c in cases} | (used_case_ids or set())
        next_index = 1
        for proposal in data.added_test_cases:
            story = revised_by_id.get(proposal.story_id)
            # Cases accompanying a rejected criteria revision may use a stale index space.
            if story is None or story.id in rejected:
                continue
            while f"TC-{next_index:03d}" in used_ids:
                next_index += 1
            case = TestCaseAgent.build(proposal, story, next_index)
            if case is not None:
                new_cases.append(case)
                used_ids.add(case.id)
        return revised, new_cases, notes
