from .context_builder import ContextBuilder
from .prompt_builder import PromptBuilder
from .answer_generator import AnswerGenerator
from .models import StudentSearchResults
from .models import StudentSearchResultsAndAnswer
from tqdm import tqdm
from .models import MinimalAnswer


class BatchAnswerGenerator:
    """Generate grounded answers for a dataset of questions."""

    def __init__(
        self,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        answer_generator: AnswerGenerator
    ) -> None:
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.answer_generator = answer_generator

    def generate_all(
        self,
        search_results: StudentSearchResults
    ) -> StudentSearchResultsAndAnswer:
        """Generate answers for all previously retrieved search results."""

        results: list[MinimalAnswer] = []
        for search in tqdm(search_results.search_results,
                           desc="Generating answers"
                           ):

            if not search.retrieved_sources:
                answer = "No relevant information was found."
            else:
                context = self.context_builder.build_context(
                    search.retrieved_sources
                    )

                prompt = self.prompt_builder.build_prompt(
                    search.question, context
                    )

                answer = self.answer_generator.generate_answer(prompt)
            result = MinimalAnswer(question_id=search.question_id,
                                   question=search.question,
                                   retrieved_sources=search.retrieved_sources,
                                   answer=answer
                                   )
            results.append(result)

        return StudentSearchResultsAndAnswer(
            k=search_results.k,
            search_results=results
        )
