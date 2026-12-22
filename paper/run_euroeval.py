"""Run native EuroEval on hash-verified, local MultiIFEval CSV inputs."""

import argparse
import json
from pathlib import Path

from euroeval import Benchmarker
from euroeval.enums import GenerativeType
from euroeval.languages import get_language
from ifeval_euroeval import AUDIT_DIR, PROJECT_ROOT, configs, export_inputs


def main() -> None:
    """Export frozen inputs and optionally invoke native zero-shot EuroEval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="Model ID")
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_DIR)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".euroeval_cache/ifeval-native-v1")
    )
    parser.add_argument("--num-iterations", type=int, default=10)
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
    if args.num_iterations < 1:
        parser.error("--num-iterations must be positive")
    if not args.export_only and not args.model:
        parser.error("--model is required unless --export-only is used")
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.max_generated_tokens is not None and args.max_generated_tokens < 1:
        parser.error("--max-generated-tokens must be positive")
    manifest = json.loads((args.audit_dir / "frozen-file-manifest.json").read_text())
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
        args.audit_dir,
        args.project_root,
        args.input_dir,
        selected,
        limit=args.max_examples,
    )
    if args.export_only:
        return
    registry = {}
    for code in selected:
        language = get_language(code)
        if language is None:
            parser.error(f"EuroEval cannot resolve released language {code!r}")
        registry[code] = language
    datasets = configs(
        args.input_dir,
        selected,
        registry,
        smoke=args.max_examples is not None,
        max_generated_tokens=(
            args.max_generated_tokens
            if args.max_generated_tokens is not None
            else 64
            if args.max_examples is not None
            else None
        ),
    )
    Benchmarker(
        dataset=datasets,
        language=selected,
        few_shot=False,
        evaluate_test_split=True,
        num_iterations=args.num_iterations,
        raise_errors=True,
        api_base=args.api_base,
        generative_type=GenerativeType[args.generative_type.upper()]
        if args.generative_type
        else None,
        cache_dir=str(args.cache_dir),
    ).benchmark(model=args.model)


if __name__ == "__main__":
    main()
