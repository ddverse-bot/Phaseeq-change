#!/usr/bin/env python
"""Run the nine PhaseWarp ablations at 10% and 20% labelled data, seed 0.

Place beside train.py, warp.py, common.py and model.py in src/exp1.
The original repository files are never modified.

Default: 18 runs, 6,000 iterations each.
Example smoke test:
  python run_phasewarp_ablations.py --cache cache --iters 2 --eval-every 1 --batch 2
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

VARIANTS = [
    "full_phasewarp", "labelled_only", "no_time_warp",
    "shifted_warp_knots", "uniform_breath_grid",
    "no_confidence_mask", "no_transient_anchors",
    "annotated_phase", "jittered_phase",
]
BUDGETS = (10, 20)
SEED = 0

RUN_CONFIG = {
    "full_phasewarp": "phase_warp",
    "labelled_only": "supervised",
    "no_time_warp": "mean_teacher",
    "shifted_warp_knots": "random_warp",
    "uniform_breath_grid": "phase_warp",
    "no_confidence_mask": "phase_warp",
    "no_transient_anchors": "phase_warp",
    "annotated_phase": "phase_warp",
    "jittered_phase": "phase_warp",
}


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Cannot apply '{label}': expected exactly one source match, got {count}. "
            "Your train.py/warp.py may differ from the supported version."
        )
    return source.replace(old, new, 1)


def validate_sources(train_src, warp_src):
    for token in (
        "from warp import warp_clip",
        "inh = pt[..., 2].cpu().numpy()",
        "confidence.view(1, 1, 2)",
        'if args.method == "phase_warp"',
    ):
        if token not in train_src:
            raise RuntimeError(f"train.py does not contain expected code: {token!r}")
    for token in (
        "def phase_boundaries(", "def transient_positions(",
        "def wsola(", "def warp_clip(",
    ):
        if token not in warp_src:
            raise RuntimeError(f"warp.py does not contain expected code: {token!r}")


def build_variant(variant, base_train, base_warp):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")

    train_src = replace_once(
        base_train, "from warp import warp_clip",
        "from warp_variant import warp_clip", "use variant warp module"
    )
    warp_src = base_warp

    if variant == "no_confidence_mask":
        old = """                mask = (
                    torch.maximum(
                        target,
                        1 - target,
                    ) >= confidence.view(1, 1, 2)
                ).float()"""
        new = """                # Ablation: no confidence filtering.
                mask = torch.ones_like(target)"""
        train_src = replace_once(train_src, old, new, "remove confidence mask")

    if variant in ("annotated_phase", "jittered_phase"):
        old = "                inh = pt[..., 2].cpu().numpy()"
        if variant == "annotated_phase":
            new = """                # Oracle diagnostic: use inhale annotations for unlabelled clips.
                inh = labels[ids_u][..., 2].astype(np.float32)"""
        else:
            new = """                # Oracle diagnostic: annotated inhale masks shifted by -2..+2 frames.
                inh = labels[ids_u][..., 2].astype(np.float32).copy()
                for jj in range(len(inh)):
                    shift = int(rng.integers(-2, 3))
                    if shift > 0:
                        inh[jj] = np.pad(inh[jj, :-shift], (shift, 0))
                    elif shift < 0:
                        inh[jj] = np.pad(inh[jj, -shift:], (0, -shift))"""
        train_src = replace_once(train_src, old, new, f"replace phase source for {variant}")

    if variant == "uniform_breath_grid":
        old = "    return np.array([e for e in edges if 0.05 < e < SECONDS - 0.05])"
        new = """    edges = np.array([e for e in edges if 0.05 < e < SECONDS - 0.05])
    if len(edges):
        edges = np.linspace(0.5, SECONDS - 0.5, len(edges))
    return edges"""
        warp_src = replace_once(warp_src, old, new, "uniform breath grid")

    if variant == "no_transient_anchors":
        start_token = "def transient_positions("
        end_token = "\n\ndef wsola("
        if warp_src.count(start_token) != 1 or warp_src.count(end_token) != 1:
            raise RuntimeError("Could not locate transient_positions() in warp.py")
        start = warp_src.index(start_token)
        end = warp_src.index(end_token, start)
        replacement = """def transient_positions(x, ratio=8.0):
    # Ablation: disable transient anchors in WSOLA.
    return np.array([], dtype=np.int64)
"""
        warp_src = warp_src[:start] + replacement + warp_src[end:]

    return train_src, warp_src


def main():
    parser = argparse.ArgumentParser(
        description="Run 9 PhaseWarp ablations x 10%/20%, seed 0."
    )
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("../../results/phasewarp_ablations"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("../../checkpoints/phasewarp_ablations"))
    parser.add_argument("--work-dir", type=Path, default=Path("../../phasewarp_ablation_work"))
    parser.add_argument("--iters", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--mu", type=float, default=0.99)
    parser.add_argument("--conf", type=float, nargs=2, default=[0.9, 0.9])
    parser.add_argument("--max-factor", type=float, default=1.2)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS,
                        help="Ablations to run; select one first for a smoke test.")
    parser.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS,
                        default=list(BUDGETS), help="Labelled fractions in percent.")
    args = parser.parse_args()

    if args.iters < 1 or args.eval_every < 1 or args.batch < 1:
        parser.error("--iters, --eval-every and --batch must be positive")

    exp_dir = Path(__file__).resolve().parent
    files = {name: exp_dir / name for name in ("train.py", "warp.py", "common.py", "model.py")}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    cache_dir = args.cache.resolve()
    for name in ("audio.npy", "labels.npy", "meta.csv"):
        if not (cache_dir / name).is_file():
            raise FileNotFoundError(f"Missing cache file: {cache_dir / name}")

    base_train = files["train.py"].read_text(encoding="utf-8")
    base_warp = files["warp.py"].read_text(encoding="utf-8")
    validate_sources(base_train, base_warp)

    out_dir, ckpt_dir, work_dir = (
        args.out.resolve(), args.checkpoint_dir.resolve(), args.work_dir.resolve()
    )
    for directory in (out_dir, ckpt_dir, work_dir):
        directory.mkdir(parents=True, exist_ok=True)

    snapshot = work_dir / "source_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        shutil.copy2(path, snapshot / name)

    manifest = {
        "variants": args.variants, "budgets_percent": args.budgets, "seed": SEED,
        "iterations": args.iters, "eval_every": args.eval_every,
        "batch_size": args.batch, "cache": str(cache_dir),
        "notes": [
            "Annotated-phase and jittered-phase are oracle-phase diagnostics.",
            "Shifted-warp-knots uses the repository random_warp control.",
            "No-time-warp uses mean_teacher; labelled-only uses supervised.",
        ],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    jobs = [(variant, pct) for pct in args.budgets for variant in args.variants]
    print(f"Experiment folder: {exp_dir}\nCache: {cache_dir}\nRuns: {len(jobs)}", flush=True)

    for run_no, (variant, pct) in enumerate(jobs, 1):
        method = RUN_CONFIG[variant]
        tag = f"{variant}_f{pct}_s{SEED}"
        ckpt = ckpt_dir / f"{tag}.pt"
        result_json = out_dir / f"{tag}.json"
        result_npz = out_dir / f"{tag}.npz"

        if ckpt.exists() and result_json.exists() and result_npz.exists():
            print(f"[{run_no}/{len(jobs)}] SKIP {tag}", flush=True)
            continue

        train_src, warp_src = build_variant(variant, base_train, base_warp)
        run_dir = work_dir / f"run_{variant}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "train_variant.py").write_text(train_src, encoding="utf-8")
        (run_dir / "warp_variant.py").write_text(warp_src, encoding="utf-8")
        shutil.copy2(files["common.py"], run_dir / "common.py")
        shutil.copy2(files["model.py"], run_dir / "model.py")

        command = [
            sys.executable, "train_variant.py",
            "--cache", str(cache_dir), "--out", str(out_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--method", method, "--frac", str(pct / 100),
            "--seed", str(SEED), "--iters", str(args.iters),
            "--eval-every", str(args.eval_every), "--batch", str(args.batch),
            "--lr", str(args.lr), "--alpha", str(args.alpha),
            "--beta", str(args.beta), "--mu", str(args.mu),
            "--conf", str(args.conf[0]), str(args.conf[1]),
            "--max-factor", str(args.max_factor),
        ]
        print(f"\n[{run_no}/{len(jobs)}] START {tag}", flush=True)
        subprocess.run(command, cwd=run_dir, check=True)

        generic = f"{method}_f{pct}_s{SEED}"
        outputs = (
            (ckpt_dir / f"{generic}.pt", ckpt),
            (out_dir / f"{generic}.json", result_json),
            (out_dir / f"{generic}.npz", result_npz),
        )
        for source, destination in outputs:
            if not source.is_file():
                raise FileNotFoundError(f"Expected training output not found: {source}")
            if destination.exists():
                destination.unlink()
            source.replace(destination)

        result = json.loads(result_json.read_text(encoding="utf-8"))
        result["variant"] = variant
        result["method"] = method
        result["ablation_seed"] = SEED
        result_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[{run_no}/{len(jobs)}] DONE {tag}", flush=True)

    rows = []
    for variant in args.variants:
        row = {"Variant": variant}
        for pct in args.budgets:
            path = out_dir / f"{variant}_f{pct}_s{SEED}.json"
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
                row[f"F1 {pct}%"] = float(np.mean([
                    result["wheeze"]["event_f1"], result["crackle"]["event_f1"]
                ]))
                row[f"AP {pct}%"] = float(np.mean([
                    result["wheeze"]["ap"], result["crackle"]["ap"]
                ]))
        rows.append(row)

    columns = ["Variant", "F1 10%", "AP 10%", "F1 20%", "AP 20%"]
    csv_path = out_dir / "phasewarp_ablation_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nAll ablation jobs complete.\nSummary: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
