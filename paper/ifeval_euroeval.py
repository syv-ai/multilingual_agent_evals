"""Prepare frozen MultiIFEval snapshots for native EuroEval scoring."""

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from datasets import DatasetDict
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
    """Verify and export released rows without repairing their constraints.

    Returns:
        Input checksums, exclusions, ordered source keys and CSV denominators.

    Raises:
        ValueError:
            If the selection, hashes, keys or reference cardinality are invalid.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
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
        source_instructions = 0
        excluded_instructions = 0
        for entry in by_language[language]:
            path = project_root / entry["path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"snapshot hash mismatch: {path}")
            for row in pq.read_table(path).to_pylist():
                key = str(row.get("key", ""))
                if not key:
                    raise ValueError("snapshot row lacks key")
                if key in keys_seen:
                    raise ValueError(f"duplicate source key {key!r}")
                keys_seen.add(key)
                ids, kwargs = row["instruction_id_list"], row["kwargs"]
                if not ids or len(ids) != len(kwargs):
                    raise ValueError(
                        f"instruction/kwargs cardinality mismatch for {key}"
                    )
                source_instructions += len(ids)
                if key in exclusions.get(language, set()):
                    excluded_instructions += len(ids)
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
        eligible_rows = len(rows)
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
            "eligible_rows": eligible_rows,
            "rows": len(rows),
            "source_instructions": source_instructions,
            "excluded_instructions": excluded_instructions,
            "eligible_instructions": source_instructions - excluded_instructions,
            "exported_instructions": sum(
                len(json.loads(row["target_text"])["instruction_id_list"])
                for row in rows
            ),
            "source_keys": [r["source_key"] for r in rows],
            "source_snapshots": by_language[language],
        }
    manifest: dict[str, object] = {
        "resource": RESOURCE,
        "revision": REVISION,
        "exclusions": exclusion_doc["version"],
        "snapshot_manifest_sha256": hashlib.sha256(
            (audit_dir / "frozen-file-manifest.json").read_bytes()
        ).hexdigest(),
        "exclusion_manifest_sha256": hashlib.sha256(
            (
                exclusions_path or audit_dir / "evaluation-exclusions-v1.json"
            ).read_bytes()
        ).hexdigest(),
        "export_limit": limit,
        "native_prompt_normalisation": (
            "Repeated newlines collapse; outer whitespace strips."
        ),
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
    """Build raw-text native configs with input-specific cache identities.

    Returns:
        Test-only configs using native bootstrap sampling with replacement.
    """
    result = []
    for code in languages:
        source = output_dir / f"multi-ifeval-frozen-{code}.csv"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        suffix = "-smoke" if smoke else ""
        token_limit = max_generated_tokens or "default"
        result.append(
            DatasetConfig(
                name=(
                    f"multi-ifeval-native-v1-{code}-{digest}{suffix}"
                    f"-tokens-{token_limit}"
                ),
                pretty_name=f"MultiIFEval frozen {code}",
                source={"test": str(source.resolve())},
                task=INSTRUCTION_FOLLOWING,
                languages=[language_objects[code]],
                prompt_prefix="",
                prompt_template="{text}",
                instruction_prompt="{text}",
                train_split=None,
                val_split=None,
                test_split="test",
                bootstrap_samples=True,
                unofficial=True,
                preprocessing_func=preprocess_references,
                max_generated_tokens=max_generated_tokens,
            )
        )
    return result


def preprocess_references(dataset: DatasetDict) -> DatasetDict:
    """Decode references on retrieval, preserving sparse kwargs after Arrow maps.

    Returns:
        Splits with unchanged prompts and retrieval-time reference decoding.
    """
    return DatasetDict(
        {
            name: split.with_transform(_reference_batch)
            for name, split in dataset.items()
        }
    )


def _reference_batch(batch: dict[str, list[object]]) -> dict[str, list[object]]:
    """Decode JSON or clean Arrow-materialised references without padding kwargs.

    Returns:
        The batch with dictionary references and absent optional kwargs removed.

    Raises:
        ValueError:
            If a reference is not an object containing a kwargs list.
    """
    if "target_text" not in batch:
        return batch
    references: list[object] = []
    for value in batch["target_text"]:
        ref = json.loads(value) if isinstance(value, str) else value
        if not isinstance(ref, dict) or not isinstance(ref.get("kwargs"), list):
            raise ValueError("reference must contain a kwargs list")
        references.append(
            {
                **ref,
                "kwargs": [
                    {key: value for key, value in kw.items() if value is not None}
                    for kw in ref["kwargs"]
                ],
            }
        )
    return {**batch, "target_text": references}
