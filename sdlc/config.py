import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    p = Path(".env")
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def _env_bool(name, default):
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true or false")
    return value in {"true", "1"}


_load_dotenv()

# Local defaults. Deployment environments can still override these values.
def data_directory() -> Path:
    return Path(os.getenv("DATA_DIR", "./data"))


LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

_integration_defaults = {
    "GITHUB_REPOSITORY": "",  # owner/repository
    "GITHUB_BASE_BRANCH": "main",
    "JIRA_BASE_URL": "",  # e.g. https://your-domain.atlassian.net
    "JIRA_PROJECT_KEY": "PROJ",
    "TESTRAIL_BASE_URL": "",  # e.g. https://your-domain.testrail.io
    "TESTRAIL_SECTION_ID": "1",
}


def integration_setting(name: str) -> str:
    return os.getenv(name, _integration_defaults.get(name, ""))


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o"))
    embedding_backend: str = "sbert"
    sbert_model: str = field(default_factory=lambda: os.getenv(
        "HUGGINGFACE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ))
    data_dir: Path = field(default_factory=data_directory)
    chunk_words: int = field(default_factory=lambda: int(os.getenv("CHUNK_WORDS", "160")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "30")))
    context_char_budget: int = field(default_factory=lambda: int(os.getenv("CONTEXT_CHAR_BUDGET", "12000")))  # context control: hard cap on retrieved text sent to the LLM

    sbert_revision: str | None = None
    embedding_batch_size: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "hybrid"))
    retrieval_candidates: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_CANDIDATES", "40")))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    min_relevance: float = field(default_factory=lambda: float(os.getenv("MIN_RELEVANCE", "0")))
    min_vector_score: float = field(default_factory=lambda: float(os.getenv("MIN_VECTOR_SCORE", "0")))
    reranker: str = field(default_factory=lambda: os.getenv("RERANKER", "none"))
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    min_rerank_score: float = field(default_factory=lambda: float(os.getenv("MIN_RERANK_SCORE", "0")))
    neighbor_radius: int = field(default_factory=lambda: int(os.getenv("NEIGHBOR_RADIUS", "1")))
    context_token_budget: int = field(default_factory=lambda: int(os.getenv("CONTEXT_TOKEN_BUDGET", "8000")))
    token_backend: str = field(default_factory=lambda: os.getenv("TOKEN_BACKEND", "conservative"))
    tokenizer_encoding: str = field(default_factory=lambda: os.getenv("TOKENIZER_ENCODING", "cl100k_base"))
    llm_context_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_CONTEXT_TOKENS", "32768")))
    llm_output_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_OUTPUT_TOKENS", "4000")))
    max_excel_cells: int = field(default_factory=lambda: int(os.getenv("MAX_EXCEL_CELLS", "1000000")))
    ocr_enabled: bool = field(default_factory=lambda: _env_bool("OCR_ENABLED", False))
    ocr_language: str = field(default_factory=lambda: os.getenv("OCR_LANGUAGE", "eng"))
    ocr_dpi: int = field(default_factory=lambda: int(os.getenv("OCR_DPI", "200")))

    def __post_init__(self):
        if self.retrieval_mode not in {"hybrid", "vector", "keyword"}:
            raise ValueError("RETRIEVAL_MODE must be hybrid, vector or keyword")
        if self.reranker not in {"none", "cross_encoder"}:
            raise ValueError("RERANKER must be none or cross_encoder")
        if self.token_backend not in {"conservative", "tiktoken"}:
            raise ValueError("TOKEN_BACKEND must be conservative or tiktoken")
        for name in ("embedding_batch_size", "retrieval_candidates", "rrf_k",
                     "context_token_budget", "max_excel_cells", "llm_context_tokens", "llm_output_tokens", "context_char_budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("chunk_words", "chunk_overlap", "neighbor_radius", "ocr_dpi"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if type(self.ocr_enabled) is not bool:
            raise ValueError("ocr_enabled must be a boolean")
        if self.retrieval_candidates > 500 or not 0 <= self.neighbor_radius <= 3:
            raise ValueError("Retrieval candidates must be <=500 and neighbor radius must be 0..3")
        if self.chunk_words < 1 or not 0 <= self.chunk_overlap < self.chunk_words:
            raise ValueError("Chunk overlap must be nonnegative and smaller than chunk_words")
        if self.llm_output_tokens + self.context_token_budget >= self.llm_context_tokens:
            raise ValueError("Source context and output reservation must fit inside the model context")
        for name in ("min_relevance", "min_rerank_score", "min_vector_score"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 72 <= self.ocr_dpi <= 600:
            raise ValueError("OCR_DPI must be between 72 and 600")
        self.data_dir = Path(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
