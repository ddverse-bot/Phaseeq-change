
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from common import CHANNELS
from model import Detector
from train import (
    load_cache,
    split_indices,
    predict,
    best_threshold,
    average_precision,
    evaluate,
    f1,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument(
        "--checkpoints", type=Path,
        default=Path("../../checkpoints/exp1")
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("../../results/exp1")
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    audio, labels, meta = load_cache(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(
        r"^(supervised|mean_teacher|random_warp|phase_warp)_f(10|20)_s([0-2])\.pt$"
    )

    files = sorted(
        p for p in args.checkpoints.glob("*.pt")
        if pattern.match(p.name)
    )

    if len(files) != 24:
        raise RuntimeError(
            f"Expected 24 checkpoints, found {len(files)}"
        )

    if args.limit:
        files = files[:args.limit]

    print(f"Evaluating {len(files)} checkpoint(s)")

    for number, checkpoint in enumerate(files, 1):
        match = pattern.match(checkpoint.name)
        method, frac_text, seed_text = match.groups()

        frac = int(frac_text) / 100
        seed = int(seed_text)

        print(
            f"\n[{number}/{len(files)}] {checkpoint.name}",
            flush=True
        )

        lab, unl, dev, test = split_indices(
            meta, frac, seed
        )

        real_frac = len(lab) / (len(lab) + len(unl))

        model = Detector().to(device)

        state = torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(state)
        model.eval()

        # Select thresholds using the development set.
        pd = predict(model, audio, dev, device)
        yd = labels[dev]

        thresholds = [
            best_threshold(
                yd[..., c].ravel(),
                pd[..., c].ravel()
            )
            for c in range(3)
        ]

        # Evaluate on the test set.
        pt = predict(model, audio, test, device)
        yt = labels[test]

        counts = evaluate(pt, yt, thresholds)
        total = counts.sum(0)

        result = {
            "method": method,
            "frac": frac,
            "seed": seed,
            "real_frac": real_frac,
            "dev_ap": float(np.mean([
                average_precision(
                    yd[..., c].ravel(),
                    pd[..., c].ravel()
                )
                for c in (0, 1)
            ])),
            "thresholds": thresholds,
            "args": {
                "checkpoint": checkpoint.name,
                "evaluation_only": True
            }
        }

        for c, name in enumerate(CHANNELS):
            result[name] = {
                "segment_f1": f1(total[c, :3]),
                "event_f1": f1(total[c, 3:]),
                "ap": average_precision(
                    yt[..., c].ravel(),
                    pt[..., c].ravel()
                )
            }

        tag = checkpoint.stem

        np.savez_compressed(
            args.out / f"{tag}.npz",
            counts=counts,
            dates=np.array([
                meta[i]["date"] for i in test
            ])
        )

        (args.out / f"{tag}.json").write_text(
            json.dumps(result, indent=2)
        )

        print(
            json.dumps(
                {name: result[name] for name in CHANNELS},
                indent=2
            ),
            flush=True
        )

    print("\nEvaluation complete. No training performed.")


if __name__ == "__main__":
    main()
