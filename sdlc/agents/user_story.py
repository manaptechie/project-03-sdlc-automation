from ..models import Requirement, RequirementStoriesResponse, StoriesResponse, UserStory, acceptance_criterion_ids
from .base import BaseAgent

from .prompts import USER_STORY_INSTR as INSTR


class UserStoryAgent(BaseAgent):
    name = "UserStoryAgent"

    def run(self, context: str, valid_labels: dict[str, str], max_items: int, query: str,
            requirements: list[Requirement] | None = None, start_index: int = 1) -> list[UserStory]:
        payload = {"max_items": max_items, "query": query}
        if requirements is not None:
            payload["requirements"] = []
            for requirement in requirements:
                source_ids = {source.chunk_id for source in requirement.sources}
                payload["requirements"].append({
                    "id": requirement.id, "text": requirement.text, "category": requirement.category,
                    "sources": [label for label, chunk_id in valid_labels.items() if chunk_id in source_ids],
                })
        schema = RequirementStoriesResponse if requirements is not None else StoriesResponse
        data = self._ask("user_stories", INSTR, context, payload, schema, recall_query=query)
        by_id = {r.id: r for r in requirements or []}
        stories = []
        for proposal in data.stories[:max_items]:
            cited = [valid_labels[x] for x in proposal.sources if x in valid_labels]
            if requirements is not None:
                if not set(proposal.requirement_ids).issubset(by_id):
                    continue
                sources = list(dict.fromkeys(s.chunk_id for rid in proposal.requirement_ids
                                             for s in by_id[rid].sources))
                if not set(cited).intersection(sources):
                    continue
            else:
                sources = list(dict.fromkeys(cited))
            if not sources:
                continue
            story_id = f"US-{start_index + len(stories):03d}"
            ids = acceptance_criterion_ids(story_id, len(proposal.acceptance_criteria))
            stories.append(UserStory(**(proposal.model_dump() | {"id": story_id, "sources": sources,
                                                                 "criterion_ids": ids})))
        return stories
