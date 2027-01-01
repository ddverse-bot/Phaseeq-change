import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train as base
from common import CHANNELS, SR, HOP
from model import Detector


def weak_augment(x):
    # The same mild gain/noise family used by the baseline.
    return base.perturb(x)


def strong_augment(x):
    """Waveform-domain strong view: wider gain/noise plus short time masks."""
    gain_db = torch.empty(len(x), 1, device=x.device).uniform_(-12.0, 12.0)
    gain = torch.pow(10.0, gain_db / 20.0)
    snr = torch.empty(len(x), 1, device=x.device).uniform_(10.0, 25.0)
    rms = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-5)
    out = gain * (
        x + torch.randn_like(x) * rms * torch.pow(10.0, -snr / 20.0)
    )

    # Up to two short masks; they are deliberately short relative to 15 s.
    for _ in range(2):
        if torch.rand(()) < 0.7:
            width = int(torch.randint(
                max(1, int(0.05 * SR)),
                int(0.25 * SR) + 1,
                ()
            ).item())
            start = int(torch.randint(
                0, max(1, out.shape[1] - width + 1), ()
            ).item())
            out[:, start:start + width] = 0

    return out


def ramp_weight(step, total_steps, max_weight=1.0):
    progress = min(float(step) / max(1.0, 0.3 * total_steps), 1.0)
    return float(max_weight * np.exp(-5.0 * (1.0 - progress) ** 2))


def masked_fixmatch_loss(logits, probs, threshold=0.90):
    # Multi-label hard pseudo-labels; retain confident positive AND negative frames.
    targets = (probs >= 0.5).to(logits.dtype)
    confidence = torch.maximum(probs, 1.0 - probs)
    mask = (confidence >= threshold).to(logits.dtype)

    per_element = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    loss = (per_element * mask).sum() / mask.sum().clamp_min(1.0)

    return loss, float(mask.mean().detach())


class ResCTDetector(Detector):
    """Detector with a variable-resolution log-mel front end.

    The input waveform remains the same 15-second signal. Sampling-rate and
    analysis-window scales are applied during feature extraction; output frames
    are interpolated back to the canonical 938-frame grid.
    """

    def _mel_fb(self, n_fft, sample_rate, device):
        n_mels = 64

        mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
        inv = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

        points = inv(
            np.linspace(mel(50.0), mel(sample_rate / 2.0), n_mels + 2)
        )
        freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)

        bank = [
            np.maximum(
                0.0,
                np.minimum(
                    (freqs - a) / (b - a),
                    (c - freqs) / (c - b)
                )
            )
            for a, b, c in zip(
                points[:-2], points[1:-1], points[2:]
            )
        ]

        return torch.as_tensor(
            np.asarray(bank),
            dtype=torch.float32,
            device=device
        )

    def forward(self, x):
        # Evaluation uses the unperturbed ResCT reference resolution.
        return self.forward_resolution(x, 1.0, 1.0)

    def forward_resolution(self, x, sr_scale=1.0, win_scale=1.0):
        batch, _ = x.shape

        new_sr = max(1000, int(round(SR * float(sr_scale))))
        new_len = max(
            2, int(round(x.shape[1] * new_sr / SR))
        )

        xr = F.interpolate(
            x.unsqueeze(1),
            size=new_len,
            mode="linear",
            align_corners=False
        ).squeeze(1)

        win_len = max(
            32, int(round(0.128 * new_sr * float(win_scale)))
        )
        n_fft = 1 << int(np.ceil(np.log2(win_len)))
        hop = max(8, int(round(0.016 * new_sr)))

        window = torch.hann_window(
            win_len,
            device=x.device,
            dtype=x.dtype
        )

        spec = torch.stft(
            xr,
            n_fft=n_fft,
            hop_length=hop,
            win_length=win_len,
            window=window,
            center=True,
            return_complex=True,
            pad_mode="constant"
        ).abs().pow(2)

        fb = self._mel_fb(n_fft, new_sr, x.device).to(spec.dtype)
        mel = torch.log(torch.matmul(fb, spec) + 1e-6)

        feat = (
            (mel - mel.mean(2, keepdim=True))
            / (mel.std(2, keepdim=True) + 1e-5)
        )

        h = self.cnn(feat.unsqueeze(1))
        h = h.flatten(1, 2).transpose(1, 2)
        logits = self.head(self.rnn(h)[0])

        if logits.shape[1] != 938:
            logits = F.interpolate(
                logits.transpose(1, 2),
                size=938,
                mode="linear",
                align_corners=False
            ).transpose(1, 2)

        return logits


def sample_log_gaussian_scale(ratio=1.25, device="cpu"):
    # ln(x) ~ N(0, (ln(ratio))^2), clipped to [0.5, 2.0].
    value = torch.exp(
        torch.randn((), device=device) * np.log(ratio)
    ).item()

    return float(np.clip(value, 0.5, 2.0))


def make_parser(method):
    p = argparse.ArgumentParser(
        description=f"PhaseEq Experiment 1: {method}"
    )

    p.add_argument("--cache", default="cache")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("../../results/exp1")
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("../../checkpoints/exp1")
    )
    p.add_argument("--frac", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="ICT Beta(alpha, alpha)"
    )
    p.add_argument(
        "--lambda-u",
        type=float,
        default=1.0,
        help="maximum unsupervised weight"
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.90,
        help="FixMatch positive/negative confidence threshold"
    )
    p.add_argument(
        "--resolution-ratio",
        type=float,
        default=1.25,
        help="ResCT log-Gaussian distortion ratio"
    )

    return p


def run(method):
    args = make_parser(method).parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    audio, labels, meta = base.load_cache(args.cache)
    lab, unl, dev, test = base.split_indices(
        meta, args.frac, args.seed
    )

    if not lab or not unl:
        raise RuntimeError(
            "This SSL run requires non-empty labelled and "
            "unlabelled training sets."
        )

    real_frac = len(lab) / (len(lab) + len(unl))

    print(
        f"{method}: labelled={len(lab)} ({real_frac:.2%}), "
        f"unlabelled={len(unl)}, dev={len(dev)}, test={len(test)}"
    )

    model_cls = ResCTDetector if method == "resct" else Detector

    student = model_cls().to(device)
    teacher = copy.deepcopy(student).requires_grad_(False).eval()

    frozen_student = (
        copy.deepcopy(student).requires_grad_(False).eval()
        if method == "resct" else None
    )

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.iters
    )

    best_score = -1.0
    best_state = None
    started = time.time()

    for step in range(1, args.iters + 1):
        student.train()

        ids = rng.choice(lab, args.batch)
        xl = base.batch_audio(audio, ids).to(device)
        yl = torch.from_numpy(
            labels[ids].astype(np.float32)
        ).to(device)

        if method == "resct":
            sr_s = sample_log_gaussian_scale(
                args.resolution_ratio, device
            )
            win_s = sample_log_gaussian_scale(
                args.resolution_ratio, device
            )
            xl_strong = xl
            logits_l = student.forward_resolution(
                xl_strong, sr_s, win_s
            )
        else:
            logits_l = student(strong_augment(xl))

        # Wheeze/crackle define the primary task; inhale remains supervised
        # as an auxiliary respiratory-phase signal.
        loss_sup = (
            base.event_loss(logits_l[..., :2], yl[..., :2])
            + F.binary_cross_entropy_with_logits(
                logits_l[..., 2], yl[..., 2]
            )
        )

        loss = loss_sup
        unsup_stat = 0.0

        ids_u = rng.choice(unl, args.batch)
        xu = base.batch_audio(audio, ids_u).to(device)

        weight = ramp_weight(
            step, args.iters, args.lambda_u
        )

        if method == "fixmatch":
            with torch.no_grad():
                probs_w = torch.sigmoid(
                    teacher(weak_augment(xu))
                )[..., :2]

            logits_s = student(
                strong_augment(xu)
            )[..., :2]

            loss_u, unsup_stat = masked_fixmatch_loss(
                logits_s, probs_w, args.conf
            )

            loss = loss + weight * loss_u

        elif method == "ict":
            # ICT: student on a convex mixture; target is the same
            # mixture of EMA-teacher predictions.
            xu2 = base.batch_audio(
                audio, rng.choice(unl, args.batch)
            ).to(device)

            lam = torch.distributions.Beta(
                args.alpha, args.alpha
            ).sample((args.batch, 1, 1)).to(device)

            mixed_x = (
                lam[:, 0, :] * xu
                + (1.0 - lam[:, 0, :]) * xu2
            )

            with torch.no_grad():
                p1 = torch.sigmoid(
                    teacher(xu)
                )[..., :2]
                p2 = torch.sigmoid(
                    teacher(xu2)
                )[..., :2]

                target = lam * p1 + (1.0 - lam) * p2

            pred = torch.sigmoid(
                student(mixed_x)
            )[..., :2]

            loss_u = F.mse_loss(pred, target)
            unsup_stat = float(loss_u.detach())

            loss = loss + weight * loss_u

        elif method == "resct":
            # Weak policy: sampling-rate perturbation only.
            # Strong policy: sampling-rate + analysis-window perturbation.
            weak_sr = sample_log_gaussian_scale(
                args.resolution_ratio, device
            )
            strong_sr = sample_log_gaussian_scale(
                args.resolution_ratio, device
            )
            strong_win = sample_log_gaussian_scale(
                args.resolution_ratio, device
            )

            xu_weak = xu
            xu_strong = xu

            with torch.no_grad():
                frozen_student.load_state_dict(
                    student.state_dict()
                )
                frozen_student.eval()

                weak_target = torch.sigmoid(
                    frozen_student.forward_resolution(
                        xu_weak, weak_sr, 1.0
                    )
                )[..., :2]

                teacher_strong = torch.sigmoid(
                    teacher.forward_resolution(
                        xu_strong, strong_sr, strong_win
                    )
                )[..., :2]

                teacher_label = torch.sigmoid(
                    teacher.forward_resolution(
                        xl_strong, sr_s, win_s
                    )
                )[..., :2]

            student_strong_logits = student.forward_resolution(
                xu_strong, strong_sr, strong_win
            )

            student_strong = torch.sigmoid(
                student_strong_logits[..., :2]
            )

            # BCE pseudo-label term from the frozen weak-view student,
            # plus teacher-student consistency on strong views.
            loss_u = F.binary_cross_entropy(
                student_strong.clamp(1e-6, 1 - 1e-6),
                weak_target
            )

            loss_ts = (
                F.mse_loss(student_strong, teacher_strong)
                + F.mse_loss(
                    torch.sigmoid(logits_l[..., :2]),
                    teacher_label
                )
            )

            loss = (
                loss
                + weight * loss_u
                + 0.5 * weight * loss_ts
            )

            unsup_stat = float(loss_u.detach())

        else:
            raise ValueError(method)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            student.parameters(), 5.0
        )

        optimizer.step()
        scheduler.step()

        # Update EMA teacher.
        with torch.no_grad():
            ema = min(0.99, step / (step + 10.0))

            for tp, sp in zip(
                teacher.parameters(), student.parameters()
            ):
                tp.mul_(ema).add_(
                    sp, alpha=1.0 - ema
                )

            for tb, sb in zip(
                teacher.buffers(), student.buffers()
            ):
                if tb.dtype.is_floating_point:
                    tb.mul_(ema).add_(
                        sb, alpha=1.0 - ema
                    )
                else:
                    tb.copy_(sb)

        if step % args.eval_every == 0 or step == args.iters:
            dev_prob = base.predict(
                teacher, audio, dev, device
            )

            score = float(np.mean([
                base.average_precision(
                    labels[dev][..., c].ravel(),
                    dev_prob[..., c].ravel()
                )
                for c in (0, 1)
            ]))

            print(
                f"step={step} "
                f"loss={loss.item():.4f} "
                f"unsup={unsup_stat:.4f} "
                f"dev_macro_AP={score:.4f} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True
            )

            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(
                    teacher.state_dict()
                )

    if best_state is None:
        raise RuntimeError(
            "No checkpoint selected; check eval interval and dev split."
        )

    teacher.load_state_dict(best_state)

    dev_prob = base.predict(
        teacher, audio, dev, device
    )
    dev_y = labels[dev]

    thresholds = [
        base.best_threshold(
            dev_y[..., c].ravel(),
            dev_prob[..., c].ravel()
        )
        for c in range(3)
    ]

    test_prob = base.predict(
        teacher, audio, test, device
    )
    test_y = labels[test]

    counts = base.evaluate(
        test_prob, test_y, thresholds
    )
    total = counts.sum(0)

    result = dict(
        method=method,
        frac=args.frac,
        real_frac=real_frac,
        seed=args.seed,
        dev_ap=best_score,
        thresholds=thresholds,
        args={
            k: str(v)
            for k, v in vars(args).items()
        }
    )

    for c, name in enumerate(CHANNELS):
        result[name] = dict(
            segment_f1=base.f1(total[c, :3]),
            event_f1=base.f1(total[c, 3:]),
            ap=base.average_precision(
                test_y[..., c].ravel(),
                test_prob[..., c].ravel()
            )
        )

    args.out.mkdir(
        parents=True, exist_ok=True
    )
    args.checkpoint_dir.mkdir(
        parents=True, exist_ok=True
    )

    tag = (
        f"{method}_f{int(round(args.frac * 100))}"
        f"_s{args.seed}"
    )

    torch.save(
        best_state,
        args.checkpoint_dir / f"{tag}.pt"
    )

    np.savez_compressed(
        args.out / f"{tag}.npz",
        counts=counts,
        dates=np.asarray([
            meta[i]["date"] for i in test
        ])
    )

    (
        args.out / f"{tag}.json"
    ).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(
        json.dumps(
            {k: result[k] for k in CHANNELS},
            indent=2
        )
    )


if __name__ == "__main__":
    raise SystemExit(
        "Import run(method) from a method-specific script; "
        "do not execute this module directly."
    )