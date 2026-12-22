"""Translation of tool calling examples."""

from copy import deepcopy
from textwrap import dedent

from .data_models import Example, TranslationOutput
from .languages import Language
from .llm import generate


def translate_example(
    example: Example,
    language: Language,
    language_example: str,
    model: str,
    api_base: str,
) -> Example:
    """Translate a tool calling example to a different language.

    Args:
        example:
            The example to translate.
        language:
            The language code to translate the example to.
        language_example:
            An example of some text written in the target language.
        model:
            The model to use for translation.
        api_base:
            The base URL for the API.

    Returns:
        The translated example.
    """
    new_example = deepcopy(example)

    prompt_template = dedent("""
        You are a professional translator from English to {language.name} (language
        code: {language.code!r}).

        Here is an example of some text written in {language.name}:

        <{language.code}-example>
        {language_example}
        </{language.code}-example>

        Here is an instruction in English:

        <example>
        {instruction}
        </example>

        You need to translate the instruction to {language.name}.

        You should return the translated instruction in JSON format, with the following
        structure:

        - `new_instruction` (str): The translated instruction.
    """).strip()

    message_indices = [0, 1] if example.question[0][0]["role"] == "system" else [0]
    for message_index in message_indices:
        prompt = prompt_template.format(
            language=language,
            language_example=language_example.replace("\n", " "),
            instruction=example.question[0][message_index]["content"],
        )
        generated_example = generate(
            prompt=prompt,
            model=model,
            api_base=api_base,
            temperature=0.0,
            response_format=TranslationOutput,
        )
        new_example.question[0][message_index]["content"] = (
            generated_example.new_instruction
        )

    return new_example
