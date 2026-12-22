"""Offline regression tests for instruction-following translation."""

from itertools import chain, repeat

import pytest
from litellm import ModelResponse

from multi_ifeval import llm
from multi_ifeval.data_models import Example, GeneratedExample, Kwarg
from multi_ifeval.languages import ABKHAZIAN, DANISH
from multi_ifeval.translation import translate_example


def test_previous_language_does_not_remove_later_language_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing a source example preserves the next language's constraints."""
    generations = chain(
        [
            GeneratedExample(
                new_prompt="Abkhazian greeting in capital letters",
                new_instruction_id_list=["change_case:capital"],
                new_kwargs=[[]],
            )
        ],
        repeat(
            GeneratedExample(
                new_prompt="Skriv en hilsen på dansk med store bogstaver.",
                new_instruction_id_list=[
                    "change_case:capital",
                    "language:response_language",
                ],
                new_kwargs=[[], [Kwarg(name="language", value="da")]],
            )
        ),
    )

    def fake_completion(**_: object) -> ModelResponse:
        return ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": next(generations).model_dump_json(),
                    }
                }
            ]
        )

    monkeypatch.setattr(llm.litellm, "completion", fake_completion)
    source = Example(
        key=1,
        prompt="Write a greeting in English using only capital letters.",
        instruction_id_list=["change_case:english_capital"],
        kwargs=[{}],
    )
    translate_example(source, ABKHAZIAN, "Example context", model="offline")
    translated = translate_example(source, DANISH, "Dansk tekst", model="offline")
    assert translated.instruction_id_list == [
        "change_case:capital",
        "language:response_language",
    ]
    assert translated.kwargs == [{}, {"language": "da"}]
