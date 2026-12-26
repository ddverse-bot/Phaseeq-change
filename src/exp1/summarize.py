"""Table over seeds, plus phase_warp - random_warp with a date-grouped bootstrap CI."""
import argparse, collections, json
from pathlib import Path
import numpy as np
from train import METHODS


def pooled_f1(c):                      # c [..., 3] = tp, fp, fn
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


ap = argparse.ArgumentParser()
ap.add_argument("--results", default="../../results/exp1", type=Path)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
runs = collections.defaultdict(dict)
for f in args.results.glob("*.json"):
    r = json.loads(f.read_text())
    r["npz"] = np.load(f.with_suffix(".npz"))
    runs[(r["frac"], r["method"])][r["seed"]] = r

print(f"{'frac':>5} {'method':<13} {'n':>2} {'class':<8} {'segment F1':>15} {'event F1':>15} {'AP':>15}")
for frac in sorted({k[0] for k in runs}):
    for m in METHODS:
        rs = list(runs.get((frac, m), {}).values())
        for name in ("wheeze", "crackle", "inhale"):
            if rs:
                cells = [np.array([r[name][k] for r in rs]) for k in ("segment_f1", "event_f1", "ap")]
                print(f"{frac:>5} {m:<13} {len(rs):>2} {name:<8} " +
                      " ".join(f"{v.mean():.3f} Â± {v.std():.3f}" for v in cells))

print("\nphase_warp minus random_warp (95% CI, resampling test recording dates)")
rng = np.random.default_rng(0)
for frac in sorted({k[0] for k in runs}):
    a, b = runs.get((frac, "phase_warp"), {}), runs.get((frac, "random_warp"), {})
    seeds = sorted(set(a) & set(b))
    if not seeds:
        continue
    dates, inv = np.unique(a[seeds[0]]["npz"]["dates"], return_inverse=True)

    def by_date(r):
        out = np.zeros((len(dates), 3, 6))
        np.add.at(out, inv, r["npz"]["counts"])
        return out

    A, B = np.stack([by_date(a[s]) for s in seeds]), np.stack([by_date(b[s]) for s in seeds])
    pick = rng.integers(0, len(dates), (args.boot, len(dates)))
    w = np.stack([np.bincount(p, minlength=len(dates)) for p in pick])
    for c, name in enumerate(("wheeze", "crackle")):
        for label, sl in (("segment", slice(0, 3)), ("event", slice(3, 6))):
            diff = (pooled_f1(np.einsum("bd,sdk->bsk", w, A[:, :, c, sl])) -
                    pooled_f1(np.einsum("bd,sdk->bsk", w, B[:, :, c, sl]))).mean(1)
            point = (pooled_f1(A[:, :, c, sl].sum(1)) - pooled_f1(B[:, :, c, sl].sum(1))).mean()
            lo, hi = np.percentile(diff, [2.5, 97.5])
            print(f"  {frac} {name:<8} {label:<7} F1 {point:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                  f"({len(seeds)} seeds, {len(dates)} dates)")

