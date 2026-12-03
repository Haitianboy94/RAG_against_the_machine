from transformers import AutoModelForCausalLM
from .token_manager import TokenManager


class AnswerGenerator:
    """Generate grounded answers using a language model."""

    def __init__(
        self,
        token_manager: TokenManager,
        max_new_tokens: int = 256
    ) -> None:
        ...

    def generate_answer(self, prompt: str) -> str:
        """Generate an answer from the provided prompt."""
        ...
