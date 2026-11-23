import sys

from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDef, FunctionCallResult, PromptItem
from .vocab import Vocabulary
from .decoder import ConstrainedDecoder
from .constraints import (
    Constraint,
    ChoiceConstraint,
    NumberConstraint,
    StringConstraint,
    BooleanConstraint,
)
from .prompts import (
    build_selection_prompt,
    build_argument_prompt,
    build_number_value_prompt,
    build_string_value_prompt,
)


def _clean_string_value(raw: str) -> str:
    """Trim a generated string value to the first line, stripped of
    surrounding whitespace and quote characters."""
    raw = raw.split("\n")[0]
    raw = raw.strip()
    raw = raw.strip("'\"")
    return raw


class FunctionCallingEngine:
    """Orchestrates two-phase function calling for each prompt."""

    def __init__(self, llm: Small_LLM_Model, fns: list[FunctionDef]) -> None:
        self.llm = llm
        self.fns = fns
        self.vocab = Vocabulary(llm.get_path_to_vocab_file())
        self.decoder = ConstrainedDecoder(llm, self.vocab)
        self._by_name = {fn.name: fn for fn in fns}

    def _value_constraint(self, type_name: str) -> Constraint:
        if type_name == "number":
            return NumberConstraint(self.vocab)
        if type_name == "string":
            return StringConstraint(self.vocab)
        if type_name == "boolean":
            return BooleanConstraint(self.vocab)
        raise ValueError(f"Unsupported parameter type: {type_name}")

    def select_function(self, prompt: str) -> FunctionDef:
        """Phase 1: the LLM picks 1 function name under a ChoiceConstraint."""
        text = build_selection_prompt(prompt, self.fns)
        prompt_ids = self.llm.encode(text).tolist()[0]
        choice = ChoiceConstraint([fn.name for fn in self.fns], self.vocab)
        self.decoder.generate(prompt_ids, [choice])
        return self._by_name[choice.result()]

    def fill_argumnts(self, prompt: str, fn: FunctionDef) -> dict[str, object]:
        """Phase 2. Number-only functions use the fast chained path (position
        disambiguates a, b). Functions with any string parameter use the
        per-parameter path, where each value gets a focused prompt."""
        has_string = any(s.type == "string" for s in fn.parameters.values())
        if has_string:
            return self._fil_per_prm(prompt, fn)
        return self._fill_chained(prompt, fn)

    def _fill_chained(self, prompt: str, fn: FunctionDef) -> dict[str, object]:
        text = build_argument_prompt(prompt, fn)
        prompt_ids = self.llm.encode(text).tolist()[0]
        chain = self.decoder.build_constraint_chain(fn)
        self.decoder.generate(prompt_ids, chain)

        values: dict[str, object] = {}
        names = list(fn.parameters.keys())
        i = 0
        for c in chain:
            if hasattr(c, "value"):
                values[names[i]] = c.value()
                i += 1
        return values

    def _fil_per_prm(self, prompt: str, fn: FunctionDef) -> dict[str, object]:
        values: dict[str, object] = {}
        for pname, spec in fn.parameters.items():
            if spec.type == "string":
                text = build_string_value_prompt(prompt, fn, pname)
            else:
                text = build_number_value_prompt(prompt, fn, pname)
            prompt_ids = self.llm.encode(text).tolist()[0]
            c = self._value_constraint(spec.type)
            self.decoder.generate(prompt_ids, [c])
            raw = c.value()
            if spec.type == "string":
                values[pname] = _clean_string_value(raw)
            else:
                values[pname] = raw
        return values

    def process(self, item: PromptItem) -> FunctionCallResult:
        fn = self.select_function(item.prompt)
        params = self.fill_argumnts(item.prompt, fn)
        return FunctionCallResult(prompt=item.prompt,
                                  fn_name=fn.name, args=params)

    def run(self, items: list[PromptItem]) -> list[FunctionCallResult]:
        results: list[FunctionCallResult] = []
        total = len(items)
        for i, item in enumerate(items, 1):
            print(f"[{i}/{total}] {item.prompt[:50]}", file=sys.stderr)
            results.append(self.process(item))
        return results