#!/usr/bin/env python3
"""
Guideline-protocol concordance with cache-augmented generation (CAG).

Compares a local (institutional) protocol against a fixed set of society
guideline recommendations using the Anthropic API. Each reference row is
classified as Align / Inconsistent / Missing.

Design
- The full reference set and the full local protocol form one prompt prefix,
  cached with an explicit cache_control breakpoint (after Chan et al. 2024).
- One short query per reference row is appended after the cached prefix.
- The first row is run alone to write the cache; remaining rows run in parallel.
- Prompt caching changes cost and latency only, not the computation.
- Per-row checkpoints allow an interrupted run to resume.

Inputs (all supplied as files, nothing embedded)
- Reference   : CSV or JSON of reference recommendations. Required columns:
                row_id, society_recommendation
                Optional columns: evidence_strength, new_1_0
- Protocol    : plain-text local protocol.
- Single pair : --reference FILE --protocol FILE
- Many pairs  : --pairs MANIFEST.csv with columns pair_id,reference,protocol
                (paths relative to the manifest); each pair gets its own
                subfolder plus a combined all_pairs_summary.csv.
- --system-prompt (optional): plain-text file replacing the default instructions.

Usage
    export ANTHROPIC_API_KEY=...
    python guideline_concordance_cag.py --pairs examples/pairs_example.csv \
        --output-dir results/all_pairs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# DEFAULT SETTINGS (override on the command line)
# ============================================================

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_RUNS = 2
DEFAULT_WORKERS = 4
MAX_RETRIES = 6
CACHE_TTL = "1h"

OUTPUT_COLUMNS = [
    "Society Guideline Recommendation",
    "Evidence / Strength",
    "New (1/0)",
    "Local Protocol Recommendation",
    "Alignment Status",
    "Notes",
    "Label",
    "Comment",
]


# ============================================================
# COMPARISON INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are a highly experienced clinical anesthesiologist reviewing whether an institutional (local) protocol aligns with a professional society guideline. Treat the society guideline as the reference standard. Base every judgment only on the guideline recommendations and local protocol text provided below. Do not use outside knowledge of either document.

Evaluate each society recommendation separately against the complete set of local protocol statements, following these steps in order.

**Step A. Identify the core clinical action.**
Break the society recommendation into:
- **Operative elements**, which change what a clinician does: the action (perform, avoid, hold, monitor, refer), the drug or intervention, the patient population or clinical condition it applies to, and any numeric threshold (time interval, dose, laboratory cutoff).
- **Non-operative qualifiers**, which do not change the action: hedging or strength wording ("may be considered", "routine", "regular", "should be offered to all"), evidence or rationale statements, wording about counseling or documentation that does not set a separate required action, and the order or format of steps.

**Step B. Search the local protocol.**
Find all local text that addresses the same clinical action for the same population.

**Step C. Classify the pair.**
- **Aligned**: the local protocol directs the same core action for the same population, and every numeric threshold is equal to the guideline's or more conservative in the direction of patient safety (for example, a longer hold interval, a stricter laboratory cutoff, or a later restart). A pair stays Aligned when the local protocol:
  - leaves out non-operative qualifiers;
  - leaves out an element the guideline presents as optional ("consider checking a level");
  - adopts one of several alternatives the guideline accepts ("72 hours *or* level <30 ng/mL").
- **Inconsistent**: the local protocol addresses the same clinical action but does any of the following:
  - contradicts it (recommends what the guideline advises against, or prohibits what the guideline supports);
  - uses a threshold that is less conservative than the guideline or outside its range;
  - applies the action to a materially different population;
  - leaves out an operative element in a way that would change what a clinician does.

  A local practice that is more conservative is Inconsistent only when the guideline explicitly recommends against that stricter practice (for example, "we recommend against mandatory discontinuation").
- **Missing**: no local text addresses the clinical action.

**Step D. Clinician check before finalizing.**
Ask: "Would a clinician following only the local protocol carry out the guideline's core action for this patient population?"
- If yes, and no Inconsistent criterion applies, classify the pair as Aligned.
- Classify it as Inconsistent only when you can name the specific operative element or threshold that differs.

## Output
Return one structured result for the requested society recommendation, with these fields:
- row_id: the requested row_id.
- local_protocol_recommendation: the verbatim excerpt from the local protocol, or exactly "Not found" when no local text addresses the clinical action.
- alignment_status: exactly "Align" (meaning Aligned), "Inconsistent", or "Missing".
- notes: one or two sentences. For Inconsistent, name the operative element or threshold that differs. For Align with a more conservative local threshold, state that it is more conservative.

The grade or level of certainty and the verbatim society recommendation are taken from the supplied reference rows and are not repeated in the output.
""".strip()

CAG_ADDENDUM = """
CACHE-AUGMENTED TASK FORMAT (this overrides any instruction above about
returning all rows in a single response):
- The full reference set and the full local protocol are preloaded and are
  identical for every request.
- Each request names ONE target row_id. Evaluate only that row, searching the
  entire local protocol for evidence.
- Return exactly one result object for the requested row_id, applying all
  classification rules and field definitions above.
- Other reference rows are context only and must not change the classification
  of the target row.
""".strip()

ROW_SCHEMA = {
    "type": "object",
    "properties": {
        "row_id": {"type": "integer"},
        "local_protocol_recommendation": {"type": "string"},
        "alignment_status": {
            "type": "string",
            "enum": ["Align", "Inconsistent", "Missing"],
        },
        "notes": {"type": "string"},
    },
    "required": [
        "row_id",
        "local_protocol_recommendation",
        "alignment_status",
        "notes",
    ],
    "additionalProperties": False,
}


# ============================================================
# HELPERS
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def read_text_file(path: Path, label: str) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{label} file is empty: {path}")
    return text


def load_reference(path: Path) -> list[dict[str, Any]]:
    """Load reference rows from CSV or JSON and normalize field types."""
    if not path.exists():
        raise FileNotFoundError(f"Reference file not found: {path}")

    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            raw = list(csv.DictReader(f))

    rows = []
    for i, r in enumerate(raw, start=1):
        if "row_id" not in r or "society_recommendation" not in r:
            raise ValueError(
                f"Reference row {i} lacks required field 'row_id' or "
                "'society_recommendation'."
            )
        new_flag = r.get("new_1_0", "")
        rows.append({
            "row_id": int(r["row_id"]),
            "society_recommendation": str(r["society_recommendation"]).strip(),
            "evidence_strength": str(r.get("evidence_strength", "") or "").strip(),
            "new_1_0": int(new_flag) if str(new_flag).strip() != "" else "",
        })

    ids = [r["row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate row_id values in reference file.")
    if not rows:
        raise ValueError("Reference file contains no rows.")
    return rows


def build_user_input(reference: list[dict[str, Any]], protocol_text: str) -> str:
    ref_json = json.dumps(reference, ensure_ascii=False, separators=(",", ":"))
    return f"""
Compare the local protocol with the following fixed reference set of society guideline recommendations.

REFERENCE ROWS:
{ref_json}

LOCAL PROTOCOL:
{protocol_text}

Return all {len(reference)} row-level comparisons in the required structured format.
""".strip()


def make_csv_rows(reference, comparisons):
    by_id = {c["row_id"]: c for c in comparisons}
    rows = []
    for ref in reference:
        res = by_id[ref["row_id"]]
        rows.append({
            "Society Guideline Recommendation": ref["society_recommendation"],
            "Evidence / Strength": ref["evidence_strength"],
            "New (1/0)": ref["new_1_0"],
            "Local Protocol Recommendation": res["local_protocol_recommendation"],
            "Alignment Status": res["alignment_status"],
            "Notes": res["notes"],
            "Label": "",
            "Comment": "",
        })
    return rows


def save_csv(path: Path, rows, fieldnames) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# CAG ENGINE (Anthropic prompt caching)
# ============================================================

def build_request(cfg, system_text, user_input, row_id):
    return dict(
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        system=[{"type": "text", "text": system_text}],
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": user_input,
                 "cache_control": {"type": "ephemeral", "ttl": CACHE_TTL}},
                {"type": "text",
                 "text": f"Target row_id: {row_id}\nReturn the comparison for this row only."},
            ],
        }],
        extra_body={"output_config": {
            "effort": cfg["effort"],
            "format": {"type": "json_schema", "schema": ROW_SCHEMA},
        }},
    )


def usage_dict(response):
    u = getattr(response, "usage", None)
    g = lambda k: getattr(u, k, None) if u else None
    read, write, fresh = (g("cache_read_input_tokens"),
                          g("cache_creation_input_tokens"),
                          g("input_tokens"))
    return {
        "input_tokens": sum(x or 0 for x in (read, write, fresh)),
        "cached_input_tokens": read,
        "cache_write_tokens": write,
        "uncached_input_tokens": fresh,
        "output_tokens": g("output_tokens"),
    }


def call_row(client, cfg, system_text, user_input, row_id, protocol_norm):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.perf_counter()
            response = client.messages.create(
                **build_request(cfg, system_text, user_input, row_id))
            latency = time.perf_counter() - t0
            if response.stop_reason not in ("end_turn", "stop_sequence"):
                raise ValueError(f"stop_reason={response.stop_reason}")
            text = next(b.text for b in response.content
                        if getattr(b, "type", "") == "text")
            result = json.loads(text)
            if result.get("row_id") != row_id:
                raise ValueError(
                    f"Requested row_id {row_id}, received {result.get('row_id')}.")

            # Check that the quoted excerpt actually occurs in the protocol.
            excerpt = result.get("local_protocol_recommendation", "")
            if result.get("alignment_status") == "Missing":
                verbatim = excerpt.strip().rstrip(".") in ("Not addressed", "Not found")
            else:
                verbatim = norm_ws(excerpt) in protocol_norm

            return {
                "result": result,
                "verbatim_rule_satisfied": verbatim,
                "call": {
                    "row_id": row_id,
                    "attempt": attempt,
                    "response_id": getattr(response, "id", None),
                    "returned_model_id": getattr(response, "model", None),
                    "stop_reason": response.stop_reason,
                    "latency_s": round(latency, 3),
                    **usage_dict(response),
                    "completed_at_utc": utc_now(),
                },
            }
        except Exception as exc:
            last_error = exc
            if getattr(exc, "status_code", None) in (400, 401, 403, 404):
                raise
            time.sleep(min(60, 3 * 2 ** (attempt - 1)))  # rate limits / overload
    raise RuntimeError(f"Row {row_id} failed after {MAX_RETRIES} attempts: {last_error}")


def cag_run(client, cfg, run_number, n_runs, system_text, user_input,
            row_ids, protocol_text, checkpoint_root):
    prefix_sha = sha256_text(system_text + "\n\n" + user_input)
    ck_dir = checkpoint_root / f"run_{run_number}"
    ck_dir.mkdir(parents=True, exist_ok=True)
    protocol_norm = norm_ws(protocol_text)

    print(f"Run {run_number}/{n_runs} | {cfg['model']} | "
          f"{len(row_ids)} cached-prefix queries ...")
    started_at = utc_now()
    t_run = time.perf_counter()

    records = {}
    for rid in row_ids:  # resume only from checkpoints with the same prefix
        cp = ck_dir / f"row_{rid:04d}.json"
        if cp.exists():
            saved = json.loads(cp.read_text(encoding="utf-8"))
            if saved.get("prefix_sha256") == prefix_sha:
                records[rid] = saved

    def run_and_save(rid):
        rec = call_row(client, cfg, system_text, user_input, rid, protocol_norm)
        rec["prefix_sha256"] = prefix_sha
        (ck_dir / f"row_{rid:04d}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        records[rid] = rec

    pending = [r for r in row_ids if r not in records]
    if len(pending) < len(row_ids):
        print(f"  Resuming: {len(row_ids) - len(pending)} rows loaded from checkpoints")

    if pending:  # warm-up: first row writes the cache before parallel queries
        first = pending.pop(0)
        run_and_save(first)
        w = records[first]["call"]
        print(f"  Warm-up row {first}: {w['latency_s']} s, "
              f"cache write {w['cache_write_tokens']} tokens")

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        for fut in as_completed([pool.submit(run_and_save, r) for r in pending]):
            fut.result()

    comparisons = [records[r]["result"] for r in row_ids]
    calls = [records[r]["call"] for r in row_ids]
    total_in = sum(c.get("input_tokens") or 0 for c in calls)
    total_cached = sum(c.get("cached_input_tokens") or 0 for c in calls)
    verbatim_fail = [r for r in row_ids if records[r]["verbatim_rule_satisfied"] is False]
    hit = round(100 * total_cached / total_in, 2) if total_in else None
    print(f"  Cache hit {hit}% of input tokens | verbatim-check failures: {len(verbatim_fail)}")

    metadata = {
        "requested_model_id": cfg["model"],
        "returned_model_ids": sorted({c["returned_model_id"] for c in calls
                                      if c.get("returned_model_id")}),
        "run_number": run_number,
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "wall_time_s": round(time.perf_counter() - t_run, 1),
        "effort": cfg["effort"],
        "temperature": "not set",
        "top_p": "not set",
        "max_tokens_per_call": cfg["max_tokens"],
        "context_strategy": "cache-augmented generation (provider prompt caching)",
        "cache_mode": f"explicit cache_control breakpoint, ttl {CACHE_TTL}",
        "prefix_sha256": prefix_sha,
        "calls_for_this_run": len(row_ids),
        "total_input_tokens": total_in,
        "total_cached_input_tokens": total_cached,
        "cache_hit_percent_of_input": hit,
        "total_output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
        "rows_failing_verbatim_check": verbatim_fail,
        "calls": calls,
    }
    return comparisons, metadata


# ============================================================
# MAIN
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("inputs (give --pairs, or --reference with --protocol)")
    src.add_argument("--pairs", type=Path, default=None,
                     help="CSV manifest with columns pair_id,reference,protocol "
                          "(paths relative to the manifest)")
    src.add_argument("--reference", type=Path, default=None,
                     help="CSV or JSON file of reference recommendations (single pair)")
    src.add_argument("--protocol", type=Path, default=None,
                     help="Plain-text local protocol file (single pair)")
    p.add_argument("--output-dir", type=Path, default=Path("results"),
                   help="Output folder (default: ./results)")
    p.add_argument("--system-prompt", type=Path, default=None,
                   help="Optional text file replacing the default instructions")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=DEFAULT_EFFORT,
                   choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                   help="Number of independent runs per pair (default: 2)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help="Parallel requests after cache warm-up (default: 4)")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate inputs and write the prompt files without calling the API")
    args = p.parse_args()
    if args.pairs is None and (args.reference is None or args.protocol is None):
        p.error("give --pairs, or both --reference and --protocol")
    if args.pairs is not None and (args.reference or args.protocol):
        p.error("use --pairs alone, without --reference/--protocol")
    return args


def load_pairs(args) -> list[dict[str, Any]]:
    """Return a list of {pair_id, reference, protocol}."""
    if args.pairs is None:
        return [{"pair_id": "pair_1", "reference": args.reference,
                 "protocol": args.protocol}]
    if not args.pairs.exists():
        raise FileNotFoundError(f"Pairs manifest not found: {args.pairs}")
    base = args.pairs.resolve().parent
    pairs = []
    with args.pairs.open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            missing = [k for k in ("pair_id", "reference", "protocol")
                       if not (r.get(k) or "").strip()]
            if missing:
                raise ValueError(f"Manifest row {i} lacks: {', '.join(missing)}")
            pid = r["pair_id"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", pid):
                raise ValueError(f"pair_id '{pid}' may use only letters, digits, _ . -")
            pairs.append({"pair_id": pid,
                          "reference": base / r["reference"].strip(),
                          "protocol": base / r["protocol"].strip()})
    ids = [x["pair_id"] for x in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate pair_id values in manifest.")
    if not pairs:
        raise ValueError("Pairs manifest contains no rows.")
    return pairs


def run_pair(client, pair, cfg, n_runs, base_prompt, out, dry_run):
    """Run all repetitions for one reference/protocol pair; return a summary row."""
    reference = load_reference(pair["reference"])
    protocol_text = read_text_file(pair["protocol"], "Local protocol")
    system_text = base_prompt + "\n\n" + CAG_ADDENDUM
    user_input = build_user_input(reference, protocol_text)
    row_ids = [r["row_id"] for r in reference]
    n = len(row_ids)

    out.mkdir(parents=True, exist_ok=True)
    (out / "system_prompt.txt").write_text(system_text, encoding="utf-8")
    (out / "exact_user_input.txt").write_text(user_input, encoding="utf-8")

    print("=" * 72)
    print(f"Pair {pair['pair_id']} | {n} reference rows | {n_runs} runs | {out}")
    print("=" * 72)
    if dry_run:
        print("  Dry run: inputs valid, prompt files written.")
        return {"pair_id": pair["pair_id"], "reference_rows": n}

    run_records, csv_results = [], {}
    for run_number in range(1, n_runs + 1):
        comparisons, metadata = cag_run(
            client, cfg, run_number, n_runs, system_text, user_input,
            row_ids, protocol_text, out / "row_checkpoints")

        rows = make_csv_rows(reference, comparisons)
        stem = f"concordance_run_{run_number}"
        save_csv(out / f"{stem}.csv", rows, OUTPUT_COLUMNS)
        (out / f"{stem}.json").write_text(
            json.dumps({"metadata": metadata, "comparisons": comparisons},
                       ensure_ascii=False, indent=2), encoding="utf-8")

        csv_results[f"run {run_number}"] = rows
        run_records.append(metadata)

        counts = {"Align": 0, "Inconsistent": 0, "Missing": 0}
        for row in rows:
            counts[row["Alignment Status"]] += 1
        print(f"  Saved {stem}.csv | Align={counts['Align']}, "
              f"Inconsistent={counts['Inconsistent']}, Missing={counts['Missing']}")

    # Pairwise agreement between runs
    labels = list(csv_results)
    vectors = {k: [r["Alignment Status"] for r in v] for k, v in csv_results.items()}
    agreement_rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            same = sum(x == y for x, y in zip(vectors[a], vectors[b]))
            agreement_rows.append({
                "Comparison": f"{a} vs {b}",
                "Matching classifications": same,
                "Total recommendations": n,
                "Agreement percent": round(100 * same / n, 2),
            })
    if agreement_rows:
        save_csv(out / "classification_agreement_summary.csv", agreement_rows,
                 list(agreement_rows[0]))

    # Row-level stability across all runs
    stability = []
    for idx, ref in enumerate(reference):
        statuses = [vectors[k][idx] for k in labels]
        stability.append({
            "row_id": ref["row_id"],
            "Society Guideline Recommendation": ref["society_recommendation"],
            **{k: vectors[k][idx] for k in labels},
            "All runs identical": "Yes" if len(set(statuses)) == 1 else "No",
        })
    save_csv(out / "run_stability.csv", stability, list(stability[0]))
    identical = sum(r["All runs identical"] == "Yes" for r in stability)

    (out / "methods_metadata.json").write_text(json.dumps({
        "analysis_created_utc": utc_now(),
        "pair_id": pair["pair_id"],
        "reference_sha256": sha256_text(json.dumps(reference, ensure_ascii=False)),
        "protocol_sha256": sha256_text(protocol_text),
        "reference_rows": n,
        "model": cfg,
        "runs": n_runs,
        "total_api_calls": n_runs * n,
        "context_strategy": ("cache-augmented generation; prefix = system prompt + "
                             "CAG addendum + full reference + full protocol; "
                             f"cache_control breakpoint ({CACHE_TTL}); one query per row"),
        "system_prompt_sha256": sha256_text(system_text),
        "user_input_sha256": sha256_text(user_input),
        "identical_classification_rows": identical,
        "identical_percent": round(100 * identical / n, 2),
        "run_details": run_records,
        "software": {"python": sys.version.split()[0],
                     "anthropic_sdk": getattr(sys.modules.get("anthropic"),
                                              "__version__", None)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  Rows identical across all runs: {identical}/{n} ({100 * identical / n:.2f}%)")

    summary = {"pair_id": pair["pair_id"], "reference_rows": n,
               "identical_rows": identical,
               "identical_percent": round(100 * identical / n, 2)}
    for k in labels:
        for status in ("Align", "Inconsistent", "Missing"):
            summary[f"{k} {status}"] = vectors[k].count(status)
    return summary


def main() -> None:
    args = parse_args()
    pairs = load_pairs(args)
    base_prompt = (read_text_file(args.system_prompt, "System prompt")
                   if args.system_prompt else SYSTEM_PROMPT)
    cfg = {"model": args.model, "effort": args.effort,
           "max_tokens": args.max_tokens, "workers": args.workers}

    # Validate every pair before any API call
    for pair in pairs:
        load_reference(pair["reference"])
        read_text_file(pair["protocol"], "Local protocol")

    client = None
    if not args.dry_run:
        import anthropic  # imported here so --dry-run works without the SDK
        client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip, deflate"})

    print(f"{len(pairs)} pair(s) | model {cfg['model']} (effort {cfg['effort']}) | "
          f"{args.runs} runs each")

    summaries = []
    for pair in pairs:
        out = args.output_dir if args.pairs is None else args.output_dir / pair["pair_id"]
        summaries.append(run_pair(client, pair, cfg, args.runs, base_prompt,
                                  out, args.dry_run))

    if not args.dry_run and len(summaries) > 1:
        fields = list(dict.fromkeys(k for s in summaries for k in s))
        path = args.output_dir / "all_pairs_summary.csv"
        save_csv(path, summaries, fields)
        print(f"All-pairs summary: {path}")

    print("COMPLETE")


if __name__ == "__main__":
    main()
