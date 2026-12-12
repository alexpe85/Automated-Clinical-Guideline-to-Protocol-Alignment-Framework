# Guideline-protocol concordance with cache-augmented generation

Classifies each recommendation of a society guideline as **Align**, **Inconsistent**, or **Missing** relative to a local institutional protocol, using the Anthropic API.

- The full reference set and full protocol are sent as one prompt prefix.
- The prefix is cached (Anthropic prompt caching, 1 h TTL); one short query per reference row follows it.
- Multiple independent runs, with pairwise agreement and row-level stability reported.
- Each quoted protocol excerpt is checked for verbatim presence in the protocol.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
```

## Inputs

| File | Format |
|---|---|
| Reference recommendations | CSV or JSON. Required: `row_id`, `society_recommendation`. Optional: `evidence_strength`, `new_1_0` |
| Local protocol | Plain text |
| System prompt (optional) | Plain text, replaces the default instructions |

See `examples/` for synthetic templates. Do not commit real protocols or guideline tables; keep them in `data/` (gitignored).

## Run

All pairs, from a manifest (`pair_id,reference,protocol`; paths relative to the manifest):

```bash
python guideline_concordance_cag.py --pairs data/pairs.csv --output-dir results/all_pairs
```

Each pair gets its own subfolder, plus `all_pairs_summary.csv` with class counts per run and run-to-run stability per pair.

Single pair:

```bash
python guideline_concordance_cag.py \
  --reference data/reference_rows.csv \
  --protocol data/local_protocol.txt \
  --output-dir results/run_01 --runs 2 --effort low
```

Use `--dry-run` to validate inputs and write the exact prompt without calling the API.

## Outputs

- `concordance_run_N.csv` / `.json`: per-row classification, quoted excerpt, notes, and per-call usage
- `classification_agreement_summary.csv`: pairwise agreement between runs
- `run_stability.csv`: row-level classification across runs
- `methods_metadata.json`: model settings, input hashes, token and cache statistics
- `row_checkpoints/`: per-row results; an interrupted run resumes from these
