"""Experiment 1: one run = (method, label fraction, seed).

python train.py --cache cache --method phase_warp --frac 0.1 --seed 0
"""
import argparse, collections, copy, csv, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import *
from model import Detector
from warp import warp_clip

METHODS = ["supervised", "mean_teacher", "random_warp", "phase_warp"]


def load_cache(cache):
    cache = Path(cache)
    meta = list(csv.DictReader(open(cache / "meta.csv")))
    return (np.load(cache / "audio.npy", mmap_mode="r"),
            np.load(cache / "labels.npy"), meta)


def split_indices(meta, frac, seed):
    idx = {s: [int(r["idx"]) for r in meta if r["split"] == s] for s in ("train", "dev", "test")}
    sizes = collections.Counter(r["date"] for r in meta if r["split"] == "train")
    order = list(np.random.default_rng(seed).permutation(sorted(sizes)))
    chosen = []
    for f in (0.1, 0.2):                               # the 10% set sits inside the 20% set
        chosen = pick_groups(order, sizes, f * len(idx["train"]), chosen)
        if frac <= f:
            break
    if frac > 0.2:
        chosen = pick_groups(order, sizes, frac * len(idx["train"]), chosen)
    chosen = set(chosen)
    lab = [i for i in idx["train"] if meta[i]["date"] in chosen]
    unl = [i for i in idx["train"] if meta[i]["date"] not in chosen]
    return lab, unl, idx["dev"], idx["test"]


def batch_audio(audio, ids):
    return torch.from_numpy(np.stack([audio[i] for i in ids]).astype(np.float32))


def perturb(x):
    """Gain and noise, applied the same way in every arm."""
    gain = 10 ** (torch.empty(len(x), 1, device=x.device).uniform_(-6, 6) / 20)
    snr = torch.empty(len(x), 1, device=x.device).uniform_(20, 40)
    rms = x.pow(2).mean(1, keepdim=True).sqrt()
    return gain * (x + torch.randn_like(x) * rms * 10 ** (-snr / 20))


def event_loss(logits, y):
    ce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum((0, 1)) + 1) / ((p + y).sum((0, 1)) + 1)
    return ce + dice.mean()


def sample_at(p, pos):
    """Linearly read p [B, T, C] at fractional frame positions pos [B, T]."""
    lo = pos.floor().long().clamp(0, p.shape[1] - 1)
    hi = (lo + 1).clamp(max=p.shape[1] - 1)
    a = (pos - lo).clamp(0, 1).unsqueeze(-1)
    take = lambda i: p.gather(1, i.unsqueeze(-1).expand(-1, -1, p.shape[2]))
    return (1 - a) * take(lo) + a * take(hi)


@torch.no_grad()
def predict(model, audio, ids, device, bs=16):
    model.eval()
    return np.concatenate([torch.sigmoid(model(batch_audio(audio, ids[i:i + bs]).to(device)))
                           .cpu().numpy() for i in range(0, len(ids), bs)])


def average_precision(y, p):
    order = np.argsort(-p, kind="stable")
    y = y[order]
    if y.sum() == 0:
        return 0.0
    return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y == 1].sum() / y.sum())


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 19)
    f = [2 * ((p > t) & (y == 1)).sum() / max((p > t).sum() + y.sum(), 1) for t in grid]
    return float(grid[int(np.argmax(f))])


def event_counts(truth, pred, iou_min=0.5):
    """One-to-one matching; returns (tp, fp, fn)."""
    ref, hyp = runs(truth), clean_runs(pred)
    used, tp = set(), 0
    for a, b in hyp:
        scores = [(max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c)), k)
                  for k, (c, d) in enumerate(ref) if k not in used]
        if scores and max(scores)[0] > iou_min:
            used.add(max(scores)[1])
            tp += 1
    return tp, len(hyp) - tp, len(ref) - tp


def evaluate(prob, y, thresholds):
    """Per-recording counts [N, class, (seg tp,fp,fn, event tp,fp,fn)]."""
    out = np.zeros((len(y), 3, 6), np.int64)
    for i in range(len(y)):
        for c in range(3):
            t, h = y[i, :, c] == 1, prob[i, :, c] > thresholds[c]
            out[i, c, :3] = (t & h).sum(), (~t & h).sum(), (t & ~h).sum()
            out[i, c, 3:] = event_counts(t, h)
    return out


def f1(c):
    tp, fp, fn = c
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="../../results/exp1", type=Path)
    ap.add_argument("--checkpoint-dir", default="../../checkpoints/exp1", type=Path)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.99)
    ap.add_argument("--conf", type=float, nargs=2, default=[0.9, 0.9], help="wheeze crackle")
    ap.add_argument("--max-factor", type=float, default=1.2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio, labels, meta = load_cache(args.cache)
    lab, unl, dev, test = split_indices(meta, args.frac, args.seed)
    real_frac = len(lab) / (len(lab) + len(unl))
    print(f"labelled {len(lab)} ({real_frac:.1%}), unlabelled {len(unl)}, "
          f"dev {len(dev)}, test {len(test)}")

    student = Detector().to(device)
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    opt = torch.optim.AdamW(student.parameters(), args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    thr_conf = torch.tensor(args.conf, device=device)
    best, best_state, t0 = -1.0, None, time.time()

    for it in range(1, args.iters + 1):
        student.train()
        ids = rng.choice(lab, args.batch)
        x = batch_audio(audio, ids).to(device)
        y = torch.from_numpy(labels[ids].astype(np.float32)).to(device)
        z = student(perturb(x))
        loss = event_loss(z[..., :2], y[..., :2]) + args.alpha * \
            F.binary_cross_entropy_with_logits(z[..., 2], y[..., 2])

        if args.method != "supervised" and unl:
            xu = batch_audio(audio, rng.choice(unl, args.batch))
            with torch.no_grad():
                pt = torch.sigmoid(teacher(xu.to(device)))
            if args.method == "mean_teacher":
                xs, g = xu, None
            else:
                mode = "phase" if args.method == "phase_warp" else "random"
                inh = pt[..., 2].cpu().numpy()
                pairs = [warp_clip(xu[k].numpy(), inh[k], mode, args.max_factor, rng)
                         for k in range(len(xu))]
                xs = torch.from_numpy(np.stack([p[0] for p in pairs]))
                g = torch.from_numpy(np.stack([p[1] for p in pairs])).to(device)
            ps = torch.sigmoid(student(perturb(xs.to(device))))
            if g is not None:
                ps = sample_at(ps, g)                     # student at g(t)
            target = pt[..., :2]
            mask = (torch.maximum(target, 1 - target) >= thr_conf).float()
            l_eq = (mask * (ps[..., :2] - target) ** 2).mean((0, 1)).sum()
            ramp = float(np.exp(-5 * (1 - min(it / (0.3 * args.iters), 1)) ** 2))
            loss = loss + args.beta * ramp * l_eq

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5)
        opt.step()
        sched.step()
        with torch.no_grad():                             # EMA, used for eval in every arm
            mu = min(args.mu, it / (it + 10))
            for a, b in zip(teacher.parameters(), student.parameters()):
                a.mul_(mu).add_(b, alpha=1 - mu)

        if it % args.eval_every == 0 or it == args.iters:
            p = predict(teacher, audio, dev, device)
            score = np.mean([average_precision(labels[dev][..., c].ravel(), p[..., c].ravel())
                             for c in (0, 1)])
            print(f"it {it} loss {loss.item():.3f} dev_AP {score:.3f} {time.time() - t0:.0f}s",
                  flush=True)
            if score > best:
                best, best_state = score, copy.deepcopy(teacher.state_dict())

    teacher.load_state_dict(best_state)
    pd, yd = predict(teacher, audio, dev, device), labels[dev]
    thresholds = [best_threshold(yd[..., c].ravel(), pd[..., c].ravel()) for c in range(3)]
    pt, yt = predict(teacher, audio, test, device), labels[test]
    counts = evaluate(pt, yt, thresholds)
    total = counts.sum(0)
    result = dict(method=args.method, frac=args.frac, seed=args.seed, real_frac=real_frac,
                  dev_ap=float(best), thresholds=thresholds, args={k: str(v) for k, v in vars(args).items()})
    for c, name in enumerate(CHANNELS):
        result[name] = dict(segment_f1=f1(total[c, :3]), event_f1=f1(total[c, 3:]),
                            ap=average_precision(yt[..., c].ravel(), pt[..., c].ravel()))

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_f{int(args.frac * 100)}_s{args.seed}"
    torch.save(best_state, args.checkpoint_dir / f"{tag}.pt")
    np.savez_compressed(args.out / f"{tag}.npz", counts=counts,
                        dates=np.array([meta[i]["date"] for i in test]))
    (args.out / f"{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in CHANNELS}, indent=2))


if __name__ == "__main__":
    main()
