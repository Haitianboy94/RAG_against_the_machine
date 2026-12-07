from .retrieval import BM25Retriever
from .context_builder import ContextBuilder
from .prompt_builder import PromptBuilder
from .answer_generator import AnswerGenerator
from .models import MinimalSource


class RAGPipeline:
    """Coordinate retrieval and grounded answer generation."""

    def __init__(
        self,
        retriever: BM25Retriever,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        answer_generator: AnswerGenerator
    ) -> None:

        self.retriever = retriever
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.answer_generator = answer_generator

    def search(self, question: str, k: int = 5) -> list[MinimalSource]:
        """Retrieve the top-k relevant sources for a question."""

        if not question.strip():
            raise ValueError("You need to ask a question to continue")
        if k < 0:
            raise ValueError("k cannot be negative")
        if k == 0:
            return []

        return self.retriever.search(question, k)

    def answer(self, question: str, k: int = 5) -> str:
        """Generate an answer grounded in retrieved sources."""

        sources = self.search(question, k)
        if not sources:
            return "No relevant information was found."

        context = self.context_builder.build_context(sources)
        prompt = self.prompt_builder.build_prompt(question, context)
        answer = self.answer_generator.generate_answer(prompt)

        return answer
