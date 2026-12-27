import json
import time
from collections.abc import Callable
from ..telemetry import record

from pydantic import BaseModel

from ..config import Settings
from ..llm import LLM, OpenAILLM, extract_json
from ..rag.tokens import TokenCounter
from ..memory import LongTermMemory, ShortTermMemory

from .prompts import BASE_SYSTEM as SYSTEM


class LLMResponseError(RuntimeError):
    """The provider returned malformed or schema-invalid output after one retry."""


class BaseAgent:
    name = "agent"

    def __init__(self, llm: LLM, short: ShortTermMemory, long: LongTermMemory):
        self.llm, self.short, self.long = llm, short, long
        self.settings = getattr(long, "settings", None) or Settings()
        self.tokens = TokenCounter(self.settings.token_backend, self.settings.tokenizer_encoding)

    def _ask(self, task: str, instructions: str, context: str, payload: dict,
             schema: type[BaseModel], recall_query: str = "", *, structured: bool = False,
             validate: Callable[[BaseModel], None] | None = None) -> BaseModel:
        conventions = self.long.recall(recall_query or instructions, k=3)
        prompt = (
            f"TASK: {task}\n{instructions}\n\n"
            f"TEAM CONVENTIONS / PAST FEEDBACK:\n{chr(10).join('- ' + c for c in conventions) or '(none)'}\n\n"
            f"RECENT AGENT ACTIVITY:\n{self.short.render() or '(none)'}\n\n"
            f"CONTEXT:\n{context or '(none)'}\n\n"
            f"INPUT_JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        response_options = {"schema": schema} if structured and isinstance(self.llm, OpenAILLM) else {}
        for _ in range(2):
            if self.tokens.count(SYSTEM + prompt) + self.settings.llm_output_tokens > self.settings.llm_context_tokens:
                raise LLMResponseError("Prompt exceeds the configured model token budget; source requirements were not truncated")
            started = time.perf_counter()
            try:
                raw = self.llm.complete(SYSTEM, prompt, max_tokens=self.settings.llm_output_tokens, **response_options)
                record(self.name, time.perf_counter() - started, self.tokens.count(SYSTEM + prompt), self.tokens.count(raw), True)
            except Exception as error:
                record(self.name, time.perf_counter() - started, self.tokens.count(SYSTEM + prompt), 0, False)
                last_error = type(error).__name__
                continue
            try:
                data = schema.model_validate(extract_json(raw))
                if validate is not None:
                    validate(data)
                self.short.add(self.name, f"{task} -> ok")
                return data
            except ValueError as err:
                last_error = err
                prompt += f"\n\nInvalid response: {err}\nReturn JSON matching the requested schema."
        raise LLMResponseError(f"{self.name}: invalid model response ({last_error})")
