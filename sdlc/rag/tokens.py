"""Token accounting without silently truncating source statements."""
class TokenCounter:
    def __init__(self, backend="conservative", encoding="cl100k_base"):
        self.backend, self.encoder = backend, None
        if backend == "tiktoken":
            try:
                import tiktoken
                self.encoder = tiktoken.get_encoding(encoding)
            except ImportError as error:
                raise ValueError("Install tiktoken before selecting TOKEN_BACKEND=tiktoken") from error
        elif backend != "conservative":
            raise ValueError(f"Unknown token backend: {backend}")

    def count(self, text):
        if self.encoder is not None:
            return len(self.encoder.encode(text, disallowed_special=()))
        # Conservative byte-level upper bound, not a model-specific token estimate.
        return len(text.encode("utf-8"))
