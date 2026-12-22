"""Run native EuroEval on hash-verified, local MultiIFEval CSV inputs."""

import argparse
import json
from pathlib import Path

from euroeval import Benchmarker
from euroeval import languages as euro_languages
from euroeval.enums import GenerativeType
from ifeval_euroeval import AUDIT_DIR, PROJECT_ROOT, configs, export_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="Model ID")
    parser.add_argument("--api-base", help="OpenAI-compatible inference API base URL")
    parser.add_argument("--generative-type", choices=("instruction_tuned", "reasoning"))
    parser.add_argument("--max-generated-tokens", type=int)
    parser.add_argument(
        "--language", action="append", help="Released language code; repeat as needed"
    )
    parser.add_argument("--max-examples", type=int, help="Nonpublishable smoke subset")
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/evaluations/ifeval-frozen")
    )
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.max_generated_tokens is not None and args.max_generated_tokens < 1:
        parser.error("--max-generated-tokens must be positive")
    manifest = json.loads((AUDIT_DIR / "frozen-file-manifest.json").read_text())
    released = sorted(
        {
            e["language"]
            for e in manifest
            if e["dataset"] == "danish-foundation-models/multi-ifeval"
        }
    )
    selected = list(dict.fromkeys(args.language or ["da", "en"]))
    if not set(selected) <= set(released):
        parser.error("one or more languages are not in the frozen release")
    export_inputs(
        AUDIT_DIR, PROJECT_ROOT, args.input_dir, selected, limit=args.max_examples
    )
    if args.export_only:
        return
    registry = {
        getattr(euro_languages, name).code_1: getattr(euro_languages, name)
        for name in dir(euro_languages)
        if name.isupper() and hasattr(getattr(euro_languages, name), "code_1")
    }
    registry.update(
        {
            getattr(euro_languages, name).code_3: getattr(euro_languages, name)
            for name in dir(euro_languages)
            if name.isupper() and hasattr(getattr(euro_languages, name), "code_3")
        }
    )
    missing = set(selected) - set(registry)
    if missing:
        parser.error(f"EuroEval has no language object for {sorted(missing)}")
    datasets = configs(
        args.input_dir, selected, registry, smoke=args.max_examples is not None
    )
    Benchmarker(
        dataset=datasets,
        language=selected,
        few_shot=False,
        evaluate_test_split=True,
        num_iterations=1,
        raise_errors=True,
        api_base=args.api_base,
        generative_type=GenerativeType[args.generative_type.upper()]
        if args.generative_type
        else None,
    ).benchmark(model=args.model)


if __name__ == "__main__":
    main()
