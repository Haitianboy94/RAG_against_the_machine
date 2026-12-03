from transformers import AutoTokenizer
from dotenv import load_dotenv
import os


class TokenManager:
    """Manage token counting and text truncation."""
    def __init__(self, model_name: str | None = None) -> None:
        load_dotenv()
        self.model_name = model_name or os.getenv("MODEL_NAME")
        if not self.model_name:
            raise ValueError("A model_name must be provided "
                             "or set in the MODEL_NAME env variable.")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the given text."""
        lst_token = self.tokenizer.encode(text, add_special_tokens=False)
        return len(lst_token)

    def truncate_text(self, text: str, max_tokens: int) -> str:
        """Truncate text to the specified token limit."""
        if max_tokens < 0:
            raise ValueError("Max_tokens can't be bellow zero")
        if max_tokens == 0:
            return ""

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text
        truncated_tokens = token_ids[:max_tokens]
        decoded_text = self.tokenizer.decode(truncated_tokens)
        return decoded_text
