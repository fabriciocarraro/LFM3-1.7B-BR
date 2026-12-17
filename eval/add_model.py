#!/usr/bin/env python3
"""Register a model in a clone of the Observatório Maritaca harness.

Copies the model's profiles to profiles/models/<id>/, adds profiles/plan.json
entries that mirror the benchmarks of a reference model (LFM3-1.7B by default),
adds the model to results/modelos.json and creates the "pending" summaries the
harness expects before a run.

Works for the rivals (with the profiles in eval/profiles/) and for LFM3-1.7B-BR,
which reuses the official LFM3-1.7B profiles so the comparison stays fair:

    # a rival, with the profiles from this repository
    python eval/add_model.py --obs observatorio-maritaca \
        --id qwen3.5-2b --profiles eval/profiles/qwen3.5-2b --meta eval/profiles/models.json

    # LFM3-1.7B-BR: same sampling, context, template and parsers as LFM3-1.7B
    python eval/add_model.py --obs observatorio-maritaca \
        --id lfm3-1.7b-br --base-profiles lfm3-1.7b \
        --hf-model fabriciocarraro/LFM3-1.7B-BR --name "LFM3-1.7B-BR" \
        --org "Fabrício Carraro" --params 1.73

Use --dry-run to see what would change without writing anything.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p: Path, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, required=True, help="clone of observatorio-maritaca")
    ap.add_argument("--id", required=True, help="model id in the harness, e.g. qwen3.5-2b")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--profiles", type=Path, help="folder with thinking.json/instruct.json (and optional *-math.json)")
    source.add_argument("--base-profiles", help="id of a model already in the harness whose profiles are copied")
    ap.add_argument("--hf-model", help="with --base-profiles: new value of 'model' (HF repo or local path)")
    ap.add_argument("--revision", default=None, help="with --base-profiles: new value of 'revision' (None = unpinned)")
    ap.add_argument("--reference", default="lfm3-1.7b", help="model whose benchmark list is mirrored")
    ap.add_argument("--modes", nargs="+", default=["thinking", "instruct"], choices=["thinking", "instruct"])
    ap.add_argument("--name")
    ap.add_argument("--org")
    ap.add_argument("--params", type=float, help="parameters in billions")
    ap.add_argument("--size-type", default="total")
    ap.add_argument("--meta", type=Path, help="JSON with metadata {id: {...}} (e.g. eval/profiles/models.json)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    obs = a.obs.resolve()
    plan_path = obs / "profiles/plan.json"
    models_path = obs / "results/modelos.json"
    for p in (plan_path, models_path):
        if not p.exists():
            sys.exit(f"{p} not found. (In a sparse clone, run: git sparse-checkout add /results/modelos.json)")
    target = obs / "profiles/models" / a.id

    # 1) profiles
    if a.profiles:
        origin = a.profiles.resolve()
        profiles = {f.name: read(f) for f in sorted(origin.glob("*.json"))}
    else:
        origin = obs / "profiles/models" / a.base_profiles
        profiles = {f.name: read(f) for f in sorted(origin.glob("*.json"))}
        for fname, prof in profiles.items():
            if a.hf_model:
                prof["model"] = a.hf_model
            prof["revision"] = a.revision
            prof["name"] = f"{a.id}-{prof.get('mode', fname.split('-')[0])}"
            prof["derived_from_profile"] = f"profiles/models/{a.base_profiles}/{fname}"
    missing = [m for m in a.modes if f"{m}.json" not in profiles]
    if missing:
        sys.exit(f"Missing profiles for modes {missing} (expected {', '.join(m + '.json' for m in missing)})")

    # 2) plan: mirror the reference model's benchmarks
    plan = read(plan_path)
    ref = [e for e in plan if e["model"] == a.reference and e["mode"] in a.modes]
    if not ref:
        sys.exit(f"Reference model '{a.reference}' is not in plan.json")
    existing = {(e["model"], e["mode"], e["benchmark"]) for e in plan}
    new_entries = []
    for e in ref:
        if (a.id, e["mode"], e["benchmark"]) in existing:
            continue
        ref_file = Path(e["profile"]).name  # e.g. instruct-math.json
        fname = ref_file if ref_file in profiles else f"{e['mode']}.json"
        new_entries.append(dict(e, model=a.id, profile=f"profiles/models/{a.id}/{fname}"))

    # 3) metadata (the harness's own field names)
    models = read(models_path)
    meta = read(a.meta).get(a.id) if a.meta else None
    if meta is None:
        meta = {"nome": a.name or a.id, "organizacao": a.org or "", "modos_avaliados": a.modes,
                "parametros_b": a.params, "tipo_tamanho": a.size_type}

    # 4) "pending" summaries: run_all.initialize() reads results/<model>/<benchmark>/<mode>/resumo.json
    #    for every model in modelos.json, so a new model needs these files.
    metrics = read(obs / "benchmarks/metrics.json")
    ref_results = obs / "results" / a.reference
    if not any(ref_results.glob("*/*/resumo.json")):
        sys.exit(f"No summaries under {ref_results}. In a sparse clone, run: "
                 f"git sparse-checkout add '/results/{a.reference}/*/*/resumo.json'")
    summaries, skipped = [], set()
    for bench in metrics:
        for mode in ("thinking", "instruct"):
            ref_summary = ref_results / bench / mode / "resumo.json"
            out = obs / "results" / a.id / bench / mode / "resumo.json"
            if out.exists():
                continue
            if not ref_summary.exists():
                skipped.add(bench)  # e.g. image benchmarks, which the text-only reference never ran
                continue
            original = read(ref_summary)
            pending = mode in a.modes
            # "registros" must be the benchmark's number of cases: export_results.py checks the generated
            # cases against it ("expected N selected cases") and fails after generation if it is 0.
            # Copied from the reference model, which runs the same cases.
            summaries.append((out, {"modelo": meta["nome"], "benchmark": original["benchmark"], "modo": mode,
                                    "status": "pendente" if pending else "nao_avaliado",
                                    "score": None, "registros": original.get("registros", 0), "arquivos": []}))

    print(f"Model: {a.id}")
    print(f"  profiles ({len(profiles)}): {', '.join(profiles)}  ->  {target.relative_to(obs)}")
    print(f"  new plan.json entries: {len(new_entries)} (mirroring '{a.reference}')")
    print(f"  modelos.json: {'already there' if a.id in models else 'new entry'} -> {meta}")
    print(f"  pending summaries in results/{a.id}/: {len(summaries)}")
    if skipped:
        print(f"  skipped (no '{a.reference}' result to mirror): {', '.join(sorted(skipped))}")
    if a.dry_run:
        print("  (dry run: nothing written)")
        return

    target.mkdir(parents=True, exist_ok=True)
    for fname, prof in profiles.items():
        write(target / fname, prof)
    readme = origin / "README.md"
    if readme.exists():
        shutil.copy(readme, target / "README.md")
    write(plan_path, plan + new_entries)
    models.setdefault(a.id, meta)
    write(models_path, models)
    for out, summary in summaries:
        out.parent.mkdir(parents=True, exist_ok=True)
        write(out, summary)
    print("  done.")


if __name__ == "__main__":
    main()
