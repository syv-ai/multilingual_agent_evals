import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq

from paper.ifeval_euroeval import export_inputs


def test_export_preserves_sparse_references_order_and_exclusions(tmp_path):
    audit = tmp_path / "audit"
    root = tmp_path / "root"
    audit.mkdir()
    snapshot = root / "snapshot.parquet"
    table = pa.Table.from_pylist(
        [
            {
                "key": "1",
                "prompt": "first\nline",
                "instruction_id_list": ["a"],
                "kwargs": [{"x": "yes", "optional": None}],
            },
            {
                "key": "2",
                "prompt": "excluded",
                "instruction_id_list": ["b"],
                "kwargs": [{}],
            },
            {
                "key": "3",
                "prompt": "last",
                "instruction_id_list": ["c"],
                "kwargs": [{"z": 2}],
            },
        ]
    )
    snapshot.parent.mkdir(parents=True)
    pq.write_table(table, snapshot)
    manifest = [
        {
            "dataset": "danish-foundation-models/multi-ifeval",
            "revision": "1c1bc2ba1b2f300711e8922908e115da503d7043",
            "language": "xx",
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
                "excluded_examples": [{"language": "xx", "key": "2"}],
            }
        )
    )
    result = export_inputs(audit, root, tmp_path / "out", ["xx"])
    import csv

    rows = list(csv.DictReader((tmp_path / "out/multi-ifeval-frozen-xx.csv").open()))
    assert [r["source_key"] for r in rows] == ["1", "3"]
    assert rows[0]["text"] == "first\nline"
    assert json.loads(rows[0]["target_text"]) == {
        "instruction_id_list": ["a"],
        "kwargs": [{"x": "yes"}],
    }
    assert result["languages"]["xx"]["rows"] == 2
