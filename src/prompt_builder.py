from .token_manager import TokenManager


class PromptBuilder:
    """Build grounded prompts within a token budget."""

    def __init__(
        self,
        token_manager: TokenManager,
        max_input_tokens: int
    ) -> None:
        ...

    def build_prompt(self, question: str, context: str) -> str:
        """Combine instructions, context and question."""
        ...