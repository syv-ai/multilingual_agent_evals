"""Offline regressions for frozen MultiIFEval exports and native scoring."""

import hashlib
import inspect
import json
import typing as t
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture(autouse=True)
def offline_native_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block network, dotenv loading and corpus downloads without faking scoring."""
    for name in (
        "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    ):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    monkeypatch.setenv("NLTK_DATA", str(tmp_path / "nltk_data"))

    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)

    def deny_network(*args: object, **kwargs: object) -> t.Never:
        """Reject any attempted network connection during native processing.

        Raises:
            AssertionError:
                Always, because this regression must stay offline.
        """
        raise AssertionError("Network is forbidden in the offline scoring regression")

    monkeypatch.setattr("socket.create_connection", deny_network)
    monkeypatch.setattr("socket.socket.connect", deny_network)

    import nltk

    monkeypatch.setattr(nltk.data, "path", [str(tmp_path / "nltk_data")])
    monkeypatch.setattr(nltk, "download", lambda *args, **kwargs: False)


@pytest.fixture
def frozen_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write release-shaped Parquet and audit metadata with one excluded row.

    Returns:
        The audit directory, snapshot root and export destination.
    """
    audit = tmp_path / "audit"
    root = tmp_path / "root"
    audit.mkdir()
    root.mkdir()
    snapshot = root / "snapshot.parquet"
    table = pa.Table.from_pylist(
        [
            {
                "key": 1,
                "prompt": "first\nline",
                "instruction_id_list": ["change_case:capital", "punctuation:no_comma"],
                "kwargs": [{"end_phrase": None}, {"end_phrase": None}],
            },
            {
                "key": 2,
                "prompt": "excluded whole row",
                "instruction_id_list": ["change_case:capital"],
                "kwargs": [{"end_phrase": None}],
            },
            {
                "key": 3,
                "prompt": "End with Audit",
                "instruction_id_list": ["startend:end_checker"],
                "kwargs": [{"end_phrase": "Audit"}],
            },
        ]
    )
    pq.write_table(table, snapshot)
    manifest = [
        {
            "dataset": "danish-foundation-models/multi-ifeval",
            "revision": "1c1bc2ba1b2f300711e8922908e115da503d7043",
            "language": "en",
            "path": "snapshot.parquet",
            "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        }
    ]
    (audit / "frozen-file-manifest.json").write_text(json.dumps(manifest))
    (audit / "evaluation-exclusions-v1.json").write_text(
        json.dumps(
            {
                "resource": manifest[0]["dataset"],
                "revision": manifest[0]["revision"],
                "version": "v1",
                "excluded_examples": [
                    {
                        "language": "en",
                        "source_key": 2,
                        "failures": [{"kind": "unsupported_id"}],
                    }
                ],
            }
        )
    )
    return audit, root, tmp_path / "out"


def test_export_preserves_sparse_references_order_and_exclusions(
    frozen_inputs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """Retain real references through native CSV loading and score exactly 2/3."""
    from euroeval import Benchmarker
    from euroeval.benchmark_config_factory import build_benchmark_config
    from euroeval.data_loading import load_raw_data
    from euroeval.data_models import BenchmarkConfigParams
    from euroeval.enums import Device
    from euroeval.languages import ENGLISH
    from euroeval.metrics.ifeval.metric import IFEvalInstructionAccuracy
    from euroeval.task_group_utils.text_to_text import compute_metrics

    from paper.ifeval_euroeval import configs, export_inputs

    audit, root, output = frozen_inputs
    result = export_inputs(audit, root, output, ["en"])
    (config,) = configs(output, ["en"], {"en": ENGLISH})
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(Benchmarker).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    defaults.update(
        dataset=config,
        language=["en"],
        cache_dir=str(tmp_path / "native-cache"),
        device=Device.CPU,
        progress_bar=False,
        save_results=False,
        api_key=None,
        custom_datasets_file=tmp_path / "no-custom-config.py",
    )
    benchmark = build_benchmark_config(BenchmarkConfigParams(**defaults))
    loaded = load_raw_data(
        dataset_config=config, cache_dir=benchmark.cache_dir, api_key=None
    )
    assert config.preprocessing_func is not None
    dataset = config.preprocessing_func(loaded)["test"]
    assert [str(key) for key in dataset["source_key"]] == ["1", "3"]
    assert dataset["text"] == ["first\nline", "End with Audit"]
    assert isinstance(dataset[0]["target_text"], dict)
    dataset = dataset.select([0, 1]).map(lambda row: dict(row))
    references = list(dataset["target_text"])
    assert references == [
        {
            "instruction_id_list": ["change_case:capital", "punctuation:no_comma"],
            "kwargs": [{}, {}],
        },
        {
            "instruction_id_list": ["startend:end_checker"],
            "kwargs": [{"end_phrase": "Audit"}],
        },
    ]
    languages = result["languages"]
    assert isinstance(languages, dict)
    assert languages["en"]["rows"] == 2
    assert languages["en"]["excluded_rows"] == 1
    metric = IFEvalInstructionAccuracy()
    direct = metric(
        predictions=["Audit", "Audit"],
        references=references,
        dataset=dataset,
        dataset_config=config,
        benchmark_config=benchmark,
    )
    integrated = compute_metrics(
        model_outputs_and_labels=(["Audit", "Audit"], references),
        dataset=dataset,
        dataset_config=config,
        benchmark_config=benchmark,
    )
    assert direct == pytest.approx(2 / 3)
    assert integrated["instruction_accuracy"] == pytest.approx(2 / 3)


def test_export_counts_instruction_denominators_after_smoke_truncation(
    frozen_inputs: tuple[Path, Path, Path],
) -> None:
    """Count checks in source, excluded, eligible and smoke-exported rows."""
    from paper.ifeval_euroeval import export_inputs

    audit, root, output = frozen_inputs
    manifest = export_inputs(audit, root, output, ["en"], limit=1)
    languages = manifest["languages"]
    assert isinstance(languages, dict)
    counts = languages["en"]
    assert (
        counts["source_rows"],
        counts["excluded_rows"],
        counts["eligible_rows"],
        counts["rows"],
    ) == (3, 1, 2, 1)
    assert (
        counts["source_instructions"],
        counts["excluded_instructions"],
        counts["eligible_instructions"],
        counts["exported_instructions"],
    ) == (4, 1, 3, 2)
    assert counts["source_keys"] == ["1"]


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("hash", "snapshot hash mismatch"),
        ("exclusion", "unknown exclusions"),
        ("cardinality", "cardinality mismatch"),
    ],
)
def test_export_rejects_corrupt_frozen_inputs(
    frozen_inputs: tuple[Path, Path, Path], corruption: str, message: str
) -> None:
    """Reject tampered snapshots, unresolved exclusions and incomplete references."""
    from paper.ifeval_euroeval import export_inputs

    audit, root, output = frozen_inputs
    manifest_path = audit / "frozen-file-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "hash":
        manifest[0]["sha256"] = "0" * 64
    elif corruption == "exclusion":
        path = audit / "evaluation-exclusions-v1.json"
        exclusions = json.loads(path.read_text())
        exclusions["excluded_examples"][0]["source_key"] = 999
        path.write_text(json.dumps(exclusions))
    else:
        snapshot = root / "snapshot.parquet"
        rows = pq.read_table(snapshot).to_pylist()
        rows[0]["kwargs"] = [{}]
        pq.write_table(pa.Table.from_pylist(rows), snapshot)
        manifest[0]["sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        export_inputs(audit, root, output, ["en"])
