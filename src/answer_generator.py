from transformers import AutoModelForCausalLM
from .token_manager import TokenManager


class AnswerGenerator:
    """Generate grounded answers using a language model."""

    def __init__(
        self,
        token_manager: TokenManager,
        max_new_tokens: int = 256
    ) -> None:
        if max_new_tokens <= 0:
            raise ValueError("Max new tokens must be greater than zero")

        self.tokenizer = token_manager.tokenizer
        self.model_name = token_manager.model_name
        if self.model_name is None:
            raise ValueError("Model name is required")

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name,
                                                          device_map="auto"
                                                          )
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate_answer(self, prompt: str) -> str:
        """Generate an answer from the provided prompt."""

        if not prompt:
            raise ValueError("You need to provide a prompt to the system")

        messages = [{
            "role": "user",
            "content": prompt
        }]

        ft_prt = self.tokenizer.apply_chat_template(messages,
                                                    tokenize=False,
                                                    add_generation_prompt=True,
                                                    enable_thinking=False
                                                    )
        inputs = self.tokenizer(
                                ft_prt,
                                return_tensors="pt",
                                add_special_tokens=False
                            )
        inputs = inputs.to(self.model.device)

        output_ids = self.model.generate(  # type: ignore[misc]
                                         **inputs,
                                         max_new_tokens=self.max_new_tokens,
                                         do_sample=False
                                         )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[0, input_length:]
        decoded_answer = self.tokenizer.decode(generated_tokens,
                                               skip_special_tokens=True
                                               )

        if not isinstance(decoded_answer, str):
            raise ValueError("Decoded answer must be a string")

        return decoded_answer.strip()
