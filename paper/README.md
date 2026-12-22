# NoDaLiDa 2027 submission

The draft now treats **MultiIFEval and MultiBFCL as separate multilingual agentic
evaluation datasets** in one paper, not as a single newly named dataset. MultiIFEval
and MultiBFCL are both released, each with 305 language configurations and
separate licences. The shared code repository keeps the two Python packages
distinct; see the [migration record](MIGRATION.md). The draft now reports pinned
release inventories and offline audits. Broad Luna results and semantically
validated paired human-reference comparisons remain outstanding.

The [official call](https://eventsignup.ku.dk/nodalida-27/call-for-papers)
requires ACL style files; `acl_latex.tex` uses `acl.sty` in `review` mode.
The bundled `acl.sty` matches the latest official ACL style-files repo revision
checked on 3 October 2026 (`d5adc823ff0f80f98c80405ca0ab66c68e684409`).
The companion `acl_natbib.bst` is from that revision (with whitespace trimmed).
There is no separate NoDaLiDa LaTeX template. The current draft is aimed at a
**regular paper** (up to eight content pages; references, optional limitations and
ethical considerations sections excluded). A four-page short or demonstration paper
would require further cuts. Appendices are optional and reviewers need not read them.
Check the current call again before submitting; the direct-submission deadline is
**18 January 2027**, ARR commitment **22 February 2027**, and camera-ready
**5 April 2027**. The direct submission system is
<https://openreview.net/group?id=NoDaLiDa/2027/Conference>. Its current invitation
closes at **19 January 2027, 11:59 UTC**, consistent with 18 January AoE.
Submission still requires author/coauthor approval.

Keep the review PDF anonymous: do not restore the author block, identify the team in
acknowledgements, or link directly to the released Hub repository, whose commit
history identifies the uploader. Arrange a reviewer-accessible anonymous copy or
other CFP-compliant access method before submission. For camera-ready, restore the
original public URLs, accurate author affiliations and acknowledgements.
MultiIFEval is at
<https://huggingface.co/datasets/danish-foundation-models/multi-ifeval>
(CC BY-NC-SA 4.0), and MultiBFCL is at
<https://huggingface.co/datasets/syvai/multi-bfcl> (CC BY-NC 4.0).
Pinned audits cover all 305 configurations of each release. MultiIFEval contains
158,668 rows and 242,855 instruction occurrences; MultiBFCL contains 762,805 rows,
2,501 per configuration. These counts do not establish semantic validation.
The exception-only IFEval policy leaves 158,612 rows and 242,765 checks. The
source/input/output joins of the four retained Danish runs are complete; the
human caches match the pinned training split, not its 11 differing test rows.
Their full-variant scores are not paired translation-effect estimates.

Offline native input preflights now cover all 305 configurations of each resource:
158,612 eligible IFEval rows and 762,805 BFCL rows. These establish local loading
and reference/content preservation, not generation, transport or semantic validity.
Persistent exports and preflight manifests are under
`~/.local/share/multilingual-agent-evals/paper-preparation/native-{ifeval,bfcl}-v1-2026-12-22/`.
The BFCL registration census confirms 31 derived plus 273 direct translated
registrations; English release inputs are configured explicitly, not substituted
with original English BFCL.

The audit maps all 25 released IFEval checker contracts. It finds 1,613
casing-constrained prompts without cased characters across 65 configurations,
which does not establish that their possible responses are uncased or invalid.
Native instruction accuracy does not certify response-language correctness.
The outcome-blind Danish comparability pilot has 298 full-reference-identical
candidates; the twelve-case pilot includes a changed Wikipedia subject and an
uncertain scope difference. All 298 keys now have provisional assistant triage
assignments, with reader count/label inconsistencies recorded and assignment
coverage checked. Neither label coverage nor the pilot is independent human
validation or approval of a primary cohort.
Six further public Turkish/reviewed-MT sources have pinned snapshots and
provisional key intersections in `reference-alignment/supplementary-v1/`; these
provenance classes must not be collapsed into fully human translation.

## Frozen IFEval evaluation

`run_euroeval.py` uses native EuroEval with hash-verified local snapshots, explicit
JSON references and predeclared whole-example exclusions. It neither downloads
the release nor changes EuroEval. Supply `frozen-file-manifest.json`,
`evaluation-exclusions-v1.json` and their referenced Parquet files from the audit
bundle; these ignored research artifacts are not included in the code checkout.
Use `--audit-dir` and `--project-root` when the inputs are elsewhere.

Export Danish inputs without model inference:

```bash
uv run --python 3.12 --locked paper/run_euroeval.py \
  --export-only --language da
```

For an authorised inference server, explicitly choose the model and language:

```bash
uv run --python 3.12 --locked paper/run_euroeval.py \
  --model MODEL_ID --api-base http://127.0.0.1:18080/v1 \
  --generative-type reasoning --language da \
  --run-dir data/evaluations/RUN/evidence \
  --cache-dir data/evaluations/RUN/native-cache
```

Defaults are Danish and English, zero-shot, test-only and ten native bootstrap
iterations. Sampling is with replacement; iterations are not independent model
generation reruns and do not guarantee full unique-example coverage. Verify
successful source IDs, outputs, references and failures before reporting results.
Inference requires a new, persistent `--run-dir` (an existing directory is
rejected). Use fresh run and cache directories when model identity or settings
change. Native `debug=True` retains output caches and source-key/reference metadata;
without it EuroEval deletes output caches. The runner constructs and calls native
EuroEval inside the run directory: `*-model-outputs.json` and
`euroeval_benchmark_results.jsonl` are written there, **not** in `--cache-dir`.
`run-manifest.json` records these locations and binds a copied
`input-manifest.json` by checksum inside the run directory. All relative input,
audit, project, cache and run paths resolve against the launching directory before
changing CWD. Retain the input CSVs alongside the run evidence.

`--max-examples` creates a distinct, nonpublishable smoke input and requests a
64-token cap unless overridden. `--max-generated-tokens` specifies a requested
limit, not proof that the server enforced it. `--num-iterations` controls native
resampling. The export manifest records input checksums, exclusions, source-key
order and per-language source, excluded, eligible and exported instruction/check
counts, including after smoke truncation (`source_instructions`,
`excluded_instructions`, `eligible_instructions`, `exported_instructions`). These
are input denominators, not successful-generation or bootstrap counts. CSVs,
run evidence and model caches must not be committed.

Exports retain raw prompt text. Native EuroEval subsequently collapses repeated
newlines and strips outer whitespace; disclose that transformation. An offline
regression verifies retrieval-time JSON decoding, sparse kwargs after dataset
selects/maps and real native CSV/reference scoring against a hand-calculated 2/3,
without inference or test-only reference decoding. Generation orchestration and
evidence retention are configured but not exercised by this regression; it does
not validate transport, tokenizer behaviour or multilingual semantic correctness.
A dummy zero score is not scoring proof.

## MultiBFCL local evaluation

**Model runs remain blocked:** offline controls expose material native scorer
differences from the inspected official candidate checker. Resolve and version
the protocol before accepting scores. The current CLI supports only
`da`, `de`, `en` and `fr`; the all-305 input preflight used explicit native
configurations and does not establish an integrated broad runner.

`run_multibfcl.py` selects a public `syvai/multi-bfcl` language subset and
locally converts its JSON-encoded conversation, functions, and possible answers
to EuroEval's tool-calling input. It does not rely on private derived mini
repositories or change EuroEval. A fresh one-example Danish dummy-model run
passed on 9 October 2026 (0% tool-calling accuracy, not a model result):

```bash
uv run --python 3.12 --locked paper/run_multibfcl.py \
  --model dummy --language da --max-examples 1
```

Use an inference backend compatible with the platform and omit `--max-examples`
to score a full language subset. API inference does not require local model
weights. The two tasks use different metrics; report them separately. EuroEval's current
text-to-text implementation requires the bootstrap path when there are no
cached outputs; consequently a full MultiBFCL run samples with replacement
and may not evaluate every distinct public row. Record the dataset revision,
bootstrap seed, number of draws, unique IDs covered, and any scorer errors.
For a model served through an OpenAI-compatible proxy, pass `--api-base` and
`--generative-type reasoning` when schema-constrained responses are unsupported.
EuroEval can mistake the proxy's dummy API key for a Hub token and report the
public BFCL release as gated. In that case, export the release's pinned `test`
split to CSV under ignored `data/evaluations/` and supply `--local-csv-dir`.
For cross-language comparisons, supply one ordered JSON list of common source
IDs with `--sample-ids-file`; public subsets need not have the same row order.
Record the source revision, exported CSV checksums and bootstrap coverage.
A one-example smoke run does not establish the model's BFCL accuracy.

## Before submission

- Complete checker/language applicability and task-compatibility decisions;
  literal warnings and matching source IDs are not semantic validation. Preserve
  release snapshots and disclose any versioned input exclusions.
- Resolve the documented native BFCL scorer differences before accepting model
  results: 41 offline controls expose optional/extra-argument, nested-value and
  parallel-order limitations. Built-in English BFCL is not English MultiBFCL;
  registration coverage does not establish full-release coverage.
- Confirm permitted automation, model identity/settings, transport, throughput,
  successful unique-ID coverage and safe retries before broad Luna runs. No new
  multilingual Qwen sweep is planned. Reuse verified compatible responses only.
- Freeze eligible human-reference pairs before outcome analysis. Report original
  sizes, overlap, exclusions and paired source-example uncertainty separately
  from full-variant scores; do not silently discard model failures.
- Resolve underlying-source redistribution/attribution and reviewer-accessible
  anonymous artifacts. The separate dataset licences do not clear every source.
- Recompile and inspect the final PDF for page limit, citation resolution,
  anonymity and layout. The current six-page draft was compiled with verified
  user-local Tectonic 0.17.0 and visually inspected. Citations resolve, with no
  BibTeX warnings or overfull boxes; underfull boxes and a bundled `lineno.sty`
  encoding warning remain. Dependencies are unchanged; research PDFs stay ignored.
- Do not interpret historical native intervals as ordinary source-bootstrap
  uncertainty: the installed aggregate uses `1.96 * SD / sqrt(B)` across
  iteration scores. Preserve the original point summaries and interval metadata;
  recompute source-example uncertainty under the frozen comparison rules. The
  inspected upstream checkout already omits the extra division, but no dependency
  upgrade was applied during this audit.
- Recheck current NoDaLiDa requirements and obtain author/coauthor approval.
  Only replace the bundled ACL style if the organisers require it.
