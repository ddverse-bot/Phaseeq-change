
import argparse
import collections
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import *
from model import Detector
from warp import warp_clip


METHODS = [
    "supervised",
    "mean_teacher",
    "random_warp",
    "phase_warp",
    "fixmatch",
    "ict",
    "resct",
]

FRACTIONS = [0.05, 0.10, 0.20, 0.50]


# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------

def load_cache(cache):
    cache = Path(cache)

    with open(cache / "meta.csv", newline="") as f:
        meta = list(csv.DictReader(f))

    return (
        np.load(cache / "audio.npy", mmap_mode="r"),
        np.load(cache / "labels.npy"),
        meta,
    )


def split_indices(meta, frac, seed):
    """
    Nested date-level labelled subsets.

    The same seed produces nested subsets for 5%, 10%, 20%, and 50%.
    Whole dates are selected to avoid splitting recordings from the
    same date across labelled and unlabelled subsets.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be between 0 and 1")

    idx = {
        split: [
            int(r["idx"])
            for r in meta
            if r["split"] == split
        ]
        for split in ("train", "dev", "test")
    }

    train_rows = [
        r for r in meta
        if r["split"] == "train"
    ]

    sizes = collections.Counter(
        r["date"] for r in train_rows
    )

    dates = sorted(sizes)

    rng = np.random.default_rng(seed)
    order = list(rng.permutation(dates))

    # Select the prefix whose cumulative size is closest
    # to the requested fraction.
    target = frac * len(idx["train"])

    cumulative = [0]
    for date in order:
        cumulative.append(
            cumulative[-1] + sizes[date]
        )

    best_k = min(
        range(1, len(cumulative)),
        key=lambda k: abs(cumulative[k] - target)
    )

    chosen = set(order[:best_k])

    lab = [
        i for i in idx["train"]
        if meta[i]["date"] in chosen
    ]

    unl = [
        i for i in idx["train"]
        if meta[i]["date"] not in chosen
    ]

    return lab, unl, idx["dev"], idx["test"]


def batch_audio(audio, ids):
    return torch.from_numpy(
        np.stack([audio[i] for i in ids]).astype(np.float32)
    )


# ---------------------------------------------------------
# AUGMENTATION
# ---------------------------------------------------------

def perturb(x):
    """Mild gain and noise augmentation."""
    gain = 10 ** (
        torch.empty(
            len(x), 1, device=x.device
        ).uniform_(-6, 6) / 20
    )

    snr = torch.empty(
        len(x), 1, device=x.device
    ).uniform_(20, 40)

    rms = x.pow(2).mean(
        1, keepdim=True
    ).sqrt().clamp_min(1e-6)

    noise = torch.randn_like(x) * rms * 10 ** (-snr / 20)

    return gain * (x + noise)


def strong_perturb(x):
    """Stronger waveform augmentation for FixMatch."""
    gain = 10 ** (
        torch.empty(
            len(x), 1, device=x.device
        ).uniform_(-12, 12) / 20
    )

    snr = torch.empty(
        len(x), 1, device=x.device
    ).uniform_(10, 25)

    rms = x.pow(2).mean(
        1, keepdim=True
    ).sqrt().clamp_min(1e-6)

    out = gain * (
        x + torch.randn_like(x) * rms * 10 ** (-snr / 20)
    )

    # Short waveform masks.
    for _ in range(2):
        if torch.rand((), device=x.device) < 0.7:
            width = int(
                torch.randint(
                    max(1, int(0.05 * SR)),
                    max(2, int(0.25 * SR)),
                    (),
                    device=x.device,
                ).item()
            )

            width = min(width, out.shape[1])

            start = int(
                torch.randint(
                    0,
                    max(1, out.shape[1] - width + 1),
                    (),
                    device=x.device,
                ).item()
            )

            out[:, start:start + width] = 0

    return out


def resolution_view(x, scale):
    """
    Create a waveform-resolution perturbation.

    The waveform is interpolated onto a different number of temporal
    samples and restored to its original length. This preserves the
    input/output duration and canonical frame grid.
    """
    original_length = x.shape[-1]

    intermediate_length = max(
        2, int(round(original_length * float(scale)))
    )

    view = F.interpolate(
        x.unsqueeze(1),
        size=intermediate_length,
        mode="linear",
        align_corners=False,
    )

    view = F.interpolate(
        view,
        size=original_length,
        mode="linear",
        align_corners=False,
    )

    return view.squeeze(1)


# ---------------------------------------------------------
# LOSSES
# ---------------------------------------------------------

def event_loss(logits, y):
    ce = F.binary_cross_entropy_with_logits(logits, y)

    p = torch.sigmoid(logits)

    dice = 1 - (
        2 * (p * y).sum((0, 1)) + 1
    ) / (
        (p + y).sum((0, 1)) + 1
    )

    return ce + dice.mean()


def sample_at(p, pos):
    """Linearly sample p [B,T,C] at fractional frame positions."""
    lo = pos.floor().long().clamp(
        0, p.shape[1] - 1
    )

    hi = (lo + 1).clamp(
        max=p.shape[1] - 1
    )

    a = (pos - lo).clamp(0, 1).unsqueeze(-1)

    def take(i):
        return p.gather(
            1,
            i.unsqueeze(-1).expand(
                -1, -1, p.shape[2]
            ),
        )

    return (1 - a) * take(lo) + a * take(hi)


def fixmatch_loss(logits, probabilities, thresholds):
    """
    Multi-label FixMatch.

    Confident positive and negative predictions are both retained.
    """
    targets = (
        probabilities >= 0.5
    ).to(logits.dtype)

    confidence = torch.maximum(
        probabilities,
        1.0 - probabilities
    )

    thresholds = thresholds.view(1, 1, -1)

    mask = (
        confidence >= thresholds
    ).to(logits.dtype)

    element_loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )

    loss = (
        element_loss * mask
    ).sum() / mask.sum().clamp_min(1.0)

    coverage = float(mask.mean().detach())

    return loss, coverage


def ramp_weight(it, total_iters):
    progress = min(
        it / max(1.0, 0.3 * total_iters),
        1.0,
    )

    return float(
        np.exp(-5 * (1 - progress) ** 2)
    )


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

@torch.no_grad()
def predict(model, audio, ids, device, bs=16):
    model.eval()

    predictions = []

    for start in range(0, len(ids), bs):
        batch_ids = ids[start:start + bs]

        x = batch_audio(
            audio, batch_ids
        ).to(device)

        predictions.append(
            torch.sigmoid(model(x)).cpu().numpy()
        )

    return np.concatenate(predictions)


def average_precision(y, p):
    order = np.argsort(-p, kind="stable")
    y = y[order]

    if y.sum() == 0:
        return 0.0

    return float(
        (
            np.cumsum(y) /
            np.arange(1, len(y) + 1)
        )[y == 1].sum() / y.sum()
    )


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 19)

    scores = [
        2 * ((p > t) & (y == 1)).sum()
        / max((p > t).sum() + y.sum(), 1)
        for t in grid
    ]

    return float(
        grid[int(np.argmax(scores))]
    )


def event_counts(truth, pred, iou_min=0.5):
    """One-to-one event matching."""
    ref = runs(truth)
    hyp = clean_runs(pred)

    used = set()
    tp = 0

    for a, b in hyp:
        scores = [
            (
                max(0, min(b, d) - max(a, c))
                / max(b, d).__sub__(min(a, c)),
                k,
            )
            for k, (c, d) in enumerate(ref)
            if k not in used
        ]

        if scores and max(scores)[0] > iou_min:
            used.add(max(scores)[1])
            tp += 1

    return tp, len(hyp) - tp, len(ref) - tp


def evaluate(prob, y, thresholds):
    """
    Per-recording counts:
    [N, class, (segment TP,FP,FN, event TP,FP,FN)].
    """
    out = np.zeros(
        (len(y), 3, 6),
        np.int64,
    )

    for i in range(len(y)):
        for c in range(3):
            truth = y[i, :, c] == 1
            pred = prob[i, :, c] > thresholds[c]

            out[i, c, :3] = (
                (truth & pred).sum(),
                (~truth & pred).sum(),
                (truth & ~pred).sum(),
            )

            out[i, c, 3:] = event_counts(
                truth, pred
            )

    return out


def f1(counts):
    tp, fp, fn = counts

    return float(
        2 * tp / max(2 * tp + fp + fn, 1)
    )


# ---------------------------------------------------------
# EMA
# ---------------------------------------------------------

@torch.no_grad()
def update_ema(teacher, student, momentum):
    for tp, sp in zip(
        teacher.parameters(),
        student.parameters(),
    ):
        tp.mul_(momentum).add_(
            sp, alpha=1 - momentum
        )

    for tb, sb in zip(
        teacher.buffers(),
        student.buffers(),
    ):
        if tb.dtype.is_floating_point:
            tb.mul_(momentum).add_(
                sb, alpha=1 - momentum
            )
        else:
            tb.copy_(sb)


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--cache", default="cache")

    ap.add_argument(
        "--out",
        default="../../results/exp1",
        type=Path,
    )

    ap.add_argument(
        "--checkpoint-dir",
        default="../../checkpoints/exp1",
        type=Path,
    )

    ap.add_argument(
        "--method",
        required=True,
        choices=METHODS,
    )

    ap.add_argument(
        "--frac",
        required=True,
        type=float,
        choices=FRACTIONS,
    )

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.99)

    ap.add_argument(
        "--conf",
        type=float,
        nargs=2,
        default=[0.9, 0.9],
        help="FixMatch/teacher confidence thresholds: wheeze crackle",
    )

    ap.add_argument(
        "--max-factor",
        type=float,
        default=1.2,
    )

    args = ap.parse_args()

    if args.alpha <= 0:
        raise ValueError("--alpha must be positive")

    if args.batch < 1 or args.iters < 1:
        raise ValueError("batch and iters must be positive")

    if any(not 0.5 <= c < 1.0 for c in args.conf):
        raise ValueError("confidence thresholds must be in [0.5, 1)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rng = np.random.default_rng(args.seed)

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    audio, labels, meta = load_cache(args.cache)

    lab, unl, dev, test = split_indices(
        meta, args.frac, args.seed
    )

    if not lab:
        raise RuntimeError("No labelled training recordings selected.")

    if args.method != "supervised" and not unl:
        raise RuntimeError(
            "This semi-supervised method requires unlabelled recordings."
        )

    real_frac = len(lab) / (
        len(lab) + len(unl)
    )

    print(
        f"Method: {args.method}\n"
        f"Requested fraction: {args.frac:.1%}\n"
        f"Actual fraction: {real_frac:.2%}\n"
        f"Labelled: {len(lab)}\n"
        f"Unlabelled: {len(unl)}\n"
        f"Dev: {len(dev)}\n"
        f"Test: {len(test)}\n"
        f"Device: {device}",
        flush=True,
    )

    student = Detector().to(device)

    teacher = copy.deepcopy(
        student
    ).requires_grad_(False).eval()

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        args.iters,
    )

    confidence = torch.tensor(
        args.conf,
        device=device,
    )

    best_score = -1.0
    best_state = None
    start_time = time.time()

    # -----------------------------------------------------
    # ITERATIONS
    # -----------------------------------------------------

    for it in range(1, args.iters + 1):
        student.train()

        ids = rng.choice(
            lab,
            args.batch,
            replace=len(lab) < args.batch,
        )

        x = batch_audio(
            audio, ids
        ).to(device)

        y = torch.from_numpy(
            labels[ids].astype(np.float32)
        ).to(device)

        # Supervised branch.
        logits = student(perturb(x))

        loss = (
            event_loss(logits[..., :2], y[..., :2])
            + args.alpha * F.binary_cross_entropy_with_logits(
                logits[..., 2],
                y[..., 2],
            )
        )

        unsup_loss_value = 0.0
        mask_coverage = 0.0

        ramp = ramp_weight(
            it, args.iters
        )

        # -------------------------------------------------
        # UNLABELLED BRANCH
        # -------------------------------------------------

        if args.method != "supervised":
            ids_u = rng.choice(
                unl,
                args.batch,
                replace=len(unl) < args.batch,
            )

            xu = batch_audio(
                audio, ids_u
            ).to(device)

            # ---------------------------------------------
            # MEAN TEACHER
            # ---------------------------------------------

            if args.method == "mean_teacher":
                with torch.no_grad():
                    target = torch.sigmoid(
                        teacher(perturb(xu))
                    )[..., :2]

                prediction = torch.sigmoid(
                    student(perturb(xu))
                )[..., :2]

                loss_u = F.mse_loss(
                    prediction,
                    target,
                )

            # ---------------------------------------------
            # RANDOM WARP / PHASE WARP
            # ---------------------------------------------

            elif args.method in (
                "random_warp",
                "phase_warp",
            ):
                with torch.no_grad():
                    pt = torch.sigmoid(
                        teacher(xu)
                    )

                mode = (
                    "phase"
                    if args.method == "phase_warp"
                    else "random"
                )

                inh = pt[..., 2].cpu().numpy()

                pairs = [
                    warp_clip(
                        xu[k].cpu().numpy(),
                        inh[k],
                        mode,
                        args.max_factor,
                        rng,
                    )
                    for k in range(len(xu))
                ]

                xs = torch.from_numpy(
                    np.stack([p[0] for p in pairs])
                ).to(device)

                grid = torch.from_numpy(
                    np.stack([p[1] for p in pairs])
                ).to(device)

                prediction = torch.sigmoid(
                    student(perturb(xs))
                )

                prediction = sample_at(
                    prediction,
                    grid,
                )

                target = pt[..., :2]

                mask = (
                    torch.maximum(
                        target,
                        1 - target,
                    ) >= confidence.view(1, 1, 2)
                ).float()

                loss_u = (
                    mask
                    * (prediction[..., :2] - target) ** 2
                ).mean((0, 1)).sum()

            # ---------------------------------------------
            # FIXMATCH
            # ---------------------------------------------

            elif args.method == "fixmatch":
                with torch.no_grad():
                    weak_probs = torch.sigmoid(
                        teacher(perturb(xu))
                    )[..., :2]

                strong_logits = student(
                    strong_perturb(xu)
                )[..., :2]

                loss_u, mask_coverage = fixmatch_loss(
                    strong_logits,
                    weak_probs,
                    confidence,
                )

            # ---------------------------------------------
            # ICT
            # ---------------------------------------------

            elif args.method == "ict":
                ids_u2 = rng.choice(
                    unl,
                    args.batch,
                    replace=len(unl) < args.batch,
                )

                xu2 = batch_audio(
                    audio, ids_u2
                ).to(device)

                # One interpolation coefficient per sample.
                lam = torch.distributions.Beta(
                    args.alpha,
                    args.alpha,
                ).sample(
                    (args.batch, 1)
                ).to(device)

                mixed_x = (
                    lam * xu
                    + (1 - lam) * xu2
                )

                with torch.no_grad():
                    p1 = torch.sigmoid(
                        teacher(xu)
                    )[..., :2]

                    p2 = torch.sigmoid(
                        teacher(xu2)
                    )[..., :2]

                    target = (
                        lam.unsqueeze(-1) * p1
                        + (1 - lam.unsqueeze(-1)) * p2
                    )

                prediction = torch.sigmoid(
                    student(mixed_x)
                )[..., :2]

                loss_u = F.mse_loss(
                    prediction,
                    target,
                )

            # ---------------------------------------------
            # RESCT
            # ---------------------------------------------

            elif args.method == "resct":
                with torch.no_grad():
                    target = torch.sigmoid(
                        teacher(xu)
                    )[..., :2]

                # Two independently sampled temporal resolutions.
                scale_a = float(
                    rng.choice([0.50, 0.75, 1.25, 1.50])
                )

                scale_b = float(
                    rng.choice([0.50, 0.75, 1.25, 1.50])
                )

                view_a = resolution_view(
                    xu, scale_a
                )

                view_b = resolution_view(
                    xu, scale_b
                )

                pred_a = torch.sigmoid(
                    student(view_a)
                )[..., :2]

                pred_b = torch.sigmoid(
                    student(view_b)
                )[..., :2]

                loss_u = (
                    F.mse_loss(pred_a, target)
                    + F.mse_loss(pred_b, target)
                    + F.mse_loss(pred_a, pred_b)
                ) / 3.0

            else:
                raise ValueError(
                    f"Unsupported method: {args.method}"
                )

            unsup_loss_value = float(
                loss_u.detach()
            )

            loss = (
                loss
                + args.beta * ramp * loss_u
            )

        # -------------------------------------------------
        # OPTIMIZATION
        # -------------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            5.0,
        )

        optimizer.step()
        scheduler.step()

        momentum = min(
            args.mu,
            it / (it + 10.0),
        )

        update_ema(
            teacher,
            student,
            momentum,
        )

        # -------------------------------------------------
        # VALIDATION / CHECKPOINT SELECTION
        # -------------------------------------------------

        if it % args.eval_every == 0 or it == args.iters:
            dev_prob = predict(
                teacher,
                audio,
                dev,
                device,
            )

            score = np.mean([
                average_precision(
                    labels[dev][..., c].ravel(),
                    dev_prob[..., c].ravel(),
                )
                for c in (0, 1)
            ])

            print(
                f"Iteration {it}/{args.iters} | "
                f"loss={loss.item():.4f} | "
                f"unsup={unsup_loss_value:.4f} | "
                f"mask={mask_coverage:.3f} | "
                f"dev_AP={score:.4f} | "
                f"time={time.time() - start_time:.0f}s",
                flush=True,
            )

            if score > best_score:
                best_score = float(score)

                best_state = copy.deepcopy(
                    teacher.state_dict()
                )

    if best_state is None:
        raise RuntimeError(
            "No validation checkpoint was selected."
        )

    teacher.load_state_dict(best_state)

    # -----------------------------------------------------
    # FINAL EVALUATION
    # -----------------------------------------------------

    dev_prob = predict(
        teacher, audio, dev, device
    )

    dev_y = labels[dev]

    thresholds = [
        best_threshold(
            dev_y[..., c].ravel(),
            dev_prob[..., c].ravel(),
        )
        for c in range(3)
    ]

    test_prob = predict(
        teacher, audio, test, device
    )

    test_y = labels[test]

    counts = evaluate(
        test_prob,
        test_y,
        thresholds,
    )

    total = counts.sum(0)

    result = {
        "method": args.method,
        "frac": args.frac,
        "real_frac": real_frac,
        "labelled_count": len(lab),
        "unlabelled_count": len(unl),
        "seed": args.seed,
        "dev_ap": best_score,
        "thresholds": thresholds,
        "args": {
            k: str(v)
            for k, v in vars(args).items()
        },
    }

    for c, name in enumerate(CHANNELS):
        result[name] = {
            "segment_f1": f1(total[c, :3]),
            "event_f1": f1(total[c, 3:]),
            "ap": average_precision(
                test_y[..., c].ravel(),
                test_prob[..., c].ravel(),
            ),
        }

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tag = (
        f"{args.method}_"
        f"f{int(round(args.frac * 100))}_"
        f"s{args.seed}"
    )

    torch.save(
        best_state,
        args.checkpoint_dir / f"{tag}.pt",
    )

    np.savez_compressed(
        args.out / f"{tag}.npz",
        counts=counts,
        dates=np.array([
            meta[i]["date"]
            for i in test
        ]),
    )

    (
        args.out / f"{tag}.json"
    ).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                k: result[k]
                for k in CHANNELS
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
