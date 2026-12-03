from .token_manager import TokenManager


class PromptBuilder:
    """Build grounded prompts within a token budget."""

    def __init__(
        self,
        token_manager: TokenManager,
        max_input_tokens: int
    ) -> None:
        self.token_manager = token_manager
        self.max_input_tokens = max_input_tokens
        if self.max_input_tokens <= 0:
            raise ValueError("Max input tokens most be greater then 0")

    def format_prompt(self, question: str, context: str) -> str:
        """Format instructions, context and question into a prompt."""

        return f"""
                Answer the question using only the provided context.
                Do not invent information.
                Context:
                {context}
                Question:
                {question}
                Answer:
                """

    def build_prompt(self, question: str, context: str) -> str:
        """Combine instructions, context and question."""

        base_prompt = self.format_prompt(question, "")
        base_tokens = self.token_manager.count_tokens(base_prompt)

        if base_tokens > self.max_input_tokens:
            raise ValueError("Insufficient token budget")

        contxt_budget = self.max_input_tokens - base_tokens
        truncate_context: str = self.token_manager.truncate_text(context,
                                                                 contxt_budget
                                                                 )

        final_prompt = self.format_prompt(question, truncate_context)
        final_tokens = self.token_manager.count_tokens(final_prompt)
        while final_tokens > self.max_input_tokens:
            contxt_budget -= 1
            truncated_context = self.token_manager.truncate_text(context,
                                                                 contxt_budget)
            
            final_prompt = self.format_prompt(question, truncated_context)
            final_tokens = self.token_manager.count_tokens(final_prompt)

        return final_prompt
