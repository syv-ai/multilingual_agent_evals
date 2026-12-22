"""Prepare frozen MultiIFEval snapshots for native EuroEval scoring."""

import csv
import hashlib
import json
from pathlib import Path

from datasets import Dataset
from euroeval import DatasetConfig
from euroeval.languages import Language
from euroeval.tasks import INSTRUCTION_FOLLOWING

RESOURCE = "danish-foundation-models/multi-ifeval"
REVISION = "1c1bc2ba1b2f300711e8922908e115da503d7043"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "data/evaluations/paper-preparation/release-audit"


def export_inputs(
    audit_dir: Path,
    project_root: Path,
    output_dir: Path,
    languages: list[str],
    exclusions_path: Path | None = None,
    limit: int | None = None,
) -> dict[str, object]:
    """Verify, filter and export frozen rows as EuroEval local CSV inputs."""
    entries = json.loads((audit_dir / "frozen-file-manifest.json").read_text())
    exclusion_doc = json.loads(
        (exclusions_path or audit_dir / "evaluation-exclusions-v1.json").read_text()
    )
    if exclusion_doc["resource"] != RESOURCE or exclusion_doc["revision"] != REVISION:
        raise ValueError("exclusion document does not match the frozen resource")
    by_language: dict[str, list[dict[str, str]]] = {}
    for entry in entries:
        if entry["dataset"] == RESOURCE and entry["revision"] == REVISION:
            by_language.setdefault(entry["language"], []).append(entry)
    missing = set(languages) - set(by_language)
    if missing:
        raise ValueError(f"unknown released languages: {sorted(missing)}")
    exclusions: dict[str, set[str]] = {}
    for item in exclusion_doc["excluded_examples"]:
        exclusions.setdefault(item["language"], set()).add(str(item["source_key"]))
    unknown_lang = set(exclusions) - set(by_language)
    if unknown_lang:
        raise ValueError(f"unknown exclusion languages: {sorted(unknown_lang)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    lang_manifest: dict[str, object] = {}
    for language in languages:
        rows = []
        keys_seen: set[str] = set()
        for entry in by_language[language]:
            path = project_root / entry["path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"snapshot hash mismatch: {path}")
            for row in Dataset.from_parquet(str(path)):
                key = str(row.get("key", ""))
                if not key:
                    raise ValueError("snapshot row lacks key")
                if key in keys_seen:
                    raise ValueError(f"duplicate source key {key!r}")
                keys_seen.add(key)
                ids, kwargs = row["instruction_id_list"], row["kwargs"]
                if len(ids) != len(kwargs):
                    raise ValueError(
                        f"instruction/kwargs cardinality mismatch for {key}"
                    )
                if key in exclusions.get(language, set()):
                    continue
                sparse = [
                    {k: v for k, v in kw.items() if v is not None} for kw in kwargs
                ]
                ref = json.dumps(
                    {"instruction_id_list": ids, "kwargs": sparse}, ensure_ascii=False
                )
                rows.append(
                    {"text": row["prompt"], "target_text": ref, "source_key": key}
                )
        unknown = exclusions.get(language, set()) - keys_seen
        if unknown:
            raise ValueError(f"unknown exclusions for {language}: {sorted(unknown)}")
        if limit is not None:
            rows = rows[:limit]
        dest = output_dir / f"multi-ifeval-frozen-{language}.csv"
        with dest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["text", "target_text", "source_key"]
            )
            writer.writeheader()
            writer.writerows(rows)
        lang_manifest[language] = {
            "path": dest.name,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "source_rows": len(keys_seen),
            "excluded_rows": len(keys_seen & exclusions.get(language, set())),
            "rows": len(rows),
            "source_keys": [r["source_key"] for r in rows],
        }
    manifest: dict[str, object] = {
        "resource": RESOURCE,
        "revision": REVISION,
        "exclusions": exclusion_doc["version"],
        "languages": lang_manifest,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest


def configs(
    output_dir: Path,
    languages: list[str],
    language_objects: dict[str, Language],
    smoke: bool = False,
    max_generated_tokens: int | None = None,
) -> list[DatasetConfig]:
    """Build native EuroEval configs for exported CSV files."""
    return [
        DatasetConfig(
            name=(
                f"multi-ifeval-{code}-{hashlib.sha256((output_dir / f'multi-ifeval-frozen-{code}.csv').read_bytes()).hexdigest()[:12]}"
                f"{'-smoke' if smoke else ''}-tokens-{max_generated_tokens or 'default'}"
            ),
            pretty_name=f"MultiIFEval frozen {code}",
            source={"test": str(output_dir / f"multi-ifeval-frozen-{code}.csv")},
            task=INSTRUCTION_FOLLOWING,
            languages=[language_objects[code]],
            train_split=None,
            val_split=None,
            test_split="test",
            bootstrap_samples=True,
            unofficial=True,
            input_column="text",
            target_column="target_text",
            max_generated_tokens=max_generated_tokens,
        )
        for code in languages
    ]
