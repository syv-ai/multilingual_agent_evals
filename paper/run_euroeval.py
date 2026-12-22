"""Run native EuroEval on hash-verified, local MultiIFEval CSV inputs."""

import argparse
import hashlib
import json
from contextlib import chdir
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
    parser.add_argument(
        "--run-dir", type=Path, help="Fresh persistent directory for native evidence"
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
    if not args.export_only and args.run_dir is None:
        parser.error("--run-dir is required for inference; use a fresh directory")
    for name in ("audit_dir", "project_root", "input_dir", "cache_dir", "run_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    if not args.export_only and args.run_dir.exists():
        parser.error("--run-dir must not exist; choose a fresh directory")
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
    args.run_dir.mkdir(parents=True)
    input_manifest = (args.input_dir / "manifest.json").read_bytes()
    retained_manifest = args.run_dir / "input-manifest.json"
    retained_manifest.write_bytes(input_manifest)
    (args.run_dir / "run-manifest.json").write_text(
        json.dumps(
            {
                "run_dir": str(args.run_dir),
                "input_manifest": str(retained_manifest),
                "input_manifest_sha256": hashlib.sha256(input_manifest).hexdigest(),
                "cache_dir": str(args.cache_dir),
                "native_model_outputs": str(args.run_dir / "*-model-outputs.json"),
                "native_results": str(
                    args.run_dir / "euroeval_benchmark_results.jsonl"
                ),
                "datasets": [dataset.name for dataset in datasets],
                "models": args.model,
                "num_iterations": args.num_iterations,
                "generative_type": args.generative_type,
                "requested_token_limits": {
                    dataset.name: dataset.max_generated_tokens for dataset in datasets
                },
                "debug": True,
            },
            indent=2,
        )
        + "\n"
    )
    with chdir(args.run_dir):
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
            debug=True,
        ).benchmark(model=args.model)


if __name__ == "__main__":
    main()
