#!/usr/bin/env python3
"""Look at a model's raw answers in the Observatório Maritaca results format.

Reads results/<model>/<benchmark>/<mode>/{resumo.json,respostas-*.json} and, for
each benchmark and mode, prints:

- the official score (resumo.json);
- % of final answers with a leaked reasoning tag (<think> or </think>);
- reasoning tokens per answer (median, p75, p90);
- total generated tokens (median, p90);
- % of reasoning traces mostly in English (common-word heuristic);
- % of answers cut by the length limit and % of empty answers.

This is how the `</think>` leak of LFM3-1.7B without thinking showed up: ASSIN 2
scored 1.3, and the raw answers were right but had `</think>` in the middle.

The field names (resposta, registros, motivo_encerramento…) are the harness's own.

Examples:
    python eval/diagnose.py observatorio-maritaca/results/lfm3-1.7b
    python eval/diagnose.py results/lfm3-1.7b --benchmarks prosa-pt assin2-rte --csv diag.csv
    python eval/diagnose.py results/lfm3-1.7b --compare results/lfm3-1.7b-br
"""
import argparse
import csv
import glob
import json
import re
import statistics as st
from pathlib import Path

EN = set("the and is are we need to of that this user should it with for they answer let so but".split())
PT = set("o a de que e é não um uma para com os as do da usuário precisa resposta vamos ele mas então".split())
TAG = re.compile(r"</?think>")


def load(folder: Path):
    records = []
    for f in sorted(glob.glob(str(folder / "respostas-*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        records += d if isinstance(d, list) else d.get("registros", [])
    return records


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def language(text: str):
    w = re.findall(r"[a-zà-ú]+", (text or "").lower())
    e, p = sum(x in EN for x in w), sum(x in PT for x in w)
    return "en" if e > p else ("pt" if p > e else None)


def diagnose(mode_dir: Path):
    records = load(mode_dir)
    summary_path = mode_dir / "resumo.json"
    summary = json.load(open(summary_path, encoding="utf-8")) if summary_path.exists() else {}
    if not records:
        return None
    answers = [r.get("resposta") or "" for r in records]
    usage = [r.get("tokens") or {} for r in records]
    reasoning = [(u.get("reasoning_tokens") or (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                 for u in usage]
    generated = [u.get("completion_tokens") or 0 for u in usage]
    langs = [language(r.get("reasoning")) for r in records if r.get("reasoning")]
    finish = [r.get("motivo_encerramento") for r in records]
    n = len(records)
    return {
        "n": n,
        "score": round(summary["score"], 2) if summary.get("score") is not None else None,
        "leaked_tag_%": round(100 * sum(bool(TAG.search(a)) for a in answers) / n, 1),
        "empty_%": round(100 * sum(not a.strip() for a in answers) / n, 1),
        "cut_%": round(100 * sum(f == "length" for f in finish) / n, 1),
        "reasoning_median": st.median(reasoning) if any(reasoning) else 0,
        "reasoning_p75": pct(reasoning, .75) if any(reasoning) else 0,
        "reasoning_p90": pct(reasoning, .90) if any(reasoning) else 0,
        "generated_median": st.median(generated) if any(generated) else 0,
        "generated_p90": pct(generated, .90) if any(generated) else 0,
        "reasoning_in_english_%": round(100 * langs.count("en") / len(langs), 1) if langs else None,
    }


def scan(root: Path, benchmarks=None, modes=("thinking", "instruct")):
    rows = []
    for bench in sorted(p for p in root.iterdir() if p.is_dir()):
        if benchmarks and bench.name not in benchmarks:
            continue
        for mode in modes:
            d = diagnose(bench / mode)
            if d:
                rows.append({"model": root.name, "benchmark": bench.name, "mode": mode, **d})
    return rows


def show(rows):
    if not rows:
        print("No results found.")
        return
    cols = ["model", "benchmark", "mode", "n", "score", "leaked_tag_%", "reasoning_median", "reasoning_p90",
            "generated_median", "reasoning_in_english_%", "cut_%", "empty_%"]
    width = {c: max(len(c), *(len(str(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c)).ljust(width[c]) for c in cols))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results/<model> folder")
    ap.add_argument("--compare", type=Path, nargs="*", default=[], help="other results/<model> folders")
    ap.add_argument("--benchmarks", nargs="*")
    ap.add_argument("--modes", nargs="*", default=["thinking", "instruct"])
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args(argv)
    rows = []
    for root in [a.results, *a.compare]:
        rows += scan(root, a.benchmarks, a.modes)
    show(rows)
    if a.csv and rows:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV saved to {a.csv}")


if __name__ == "__main__":
    main()
