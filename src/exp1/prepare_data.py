"""HF_Lung_V1 -> cache/{audio.npy, labels.npy, meta.csv, summary.json}

Usage: python prepare_data.py --root /path/to/HF_Lung_V1 --out cache
"""
import argparse, collections, csv, json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt
from common import *

SOS = butter(10, 80, "highpass", fs=SR, output="sos")


def load_audio(path):
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    x = np.asarray(x, np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    raw_len = len(x)
    x = sosfiltfilt(SOS, x)
    x = np.pad(x[:N_SAMPLES], (0, max(0, N_SAMPLES - len(x))))
    peak = np.abs(x).max()
    return (x / peak if peak > 0 else x).astype(np.float32), raw_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", default="cache", type=Path)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=2027)
    args = ap.parse_args()

    files = []
    for split in ("train", "test"):
        found = sorted((args.root / split).rglob("*.wav"))
        if not found:
            raise SystemExit(f"No .wav files under {args.root / split}")
        files += [(split, p) for p in found]

    missing = [p for _, p in files if not p.with_name(p.stem + "_label.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} recordings have no label file, e.g. {missing[0]}")

    args.out.mkdir(parents=True, exist_ok=True)
    audio = np.lib.format.open_memmap(args.out / "audio.npy", "w+", np.float16,
                                      (len(files), N_SAMPLES))
    labels = np.zeros((len(files), N_FRAMES, len(CHANNELS)), np.uint8)
    rows, tags, odd_length, bad_interval = [], collections.Counter(), 0, 0

    for i, (split, path) in enumerate(files):
        audio[i], raw_len = load_audio(path)
        odd_length += abs(raw_len - N_SAMPLES) > SR // 10
        events = parse_labels(path.with_name(path.stem + "_label.txt"))
        tags.update(t for t, _, _ in events)
        bad_interval += sum(not (0 <= a < b <= SECONDS + 0.1) for _, a, b in events)
        labels[i] = events_to_frames(events)
        rows.append(dict(idx=i, name=path.stem, split=split, date=recording_date(path.stem),
                         device="littmann" if path.stem.startswith("steth") else "hf_type1"))

    # No patient IDs are released, so the recording date is the grouping unit.
    test_dates = {r["date"] for r in rows if r["split"] == "test"}
    train_dates = {r["date"] for r in rows if r["split"] == "train"}
    shared = test_dates & train_dates
    for r in rows:                      # never train on a date that is also in test
        if r["split"] == "train" and r["date"] in shared:
            r["split"] = "excluded"
    sizes = collections.Counter(r["date"] for r in rows if r["split"] == "train")
    order = list(np.random.default_rng(args.split_seed).permutation(sorted(sizes)))
    dev = set(pick_groups(order, sizes, args.dev_frac * sum(sizes.values())))
    for r in rows:
        if r["split"] == "train" and r["date"] in dev:
            r["split"] = "dev"

    np.save(args.out / "labels.npy", labels)
    audio.flush()
    with open(args.out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = dict(
        recordings=len(rows),
        by_split=dict(collections.Counter(r["split"] for r in rows)),
        by_device=dict(collections.Counter(r["device"] for r in rows)),
        date_groups={s: len({r["date"] for r in rows if r["split"] == s})
                     for s in ("train", "dev", "test")},
        event_counts=dict(tags),
        unknown_tags=sorted(set(tags) - KNOWN_TAGS),
        dates_in_both_official_splits=len(shared),
        files_not_15s=int(odd_length), bad_intervals=int(bad_interval),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Paper (PLOS ONE 2021): 9765 files (7809 train, 1956 test); I 34095, E 18349, "
          "Wheeze 8457, Rhonchi 4740, Stridor 686, D 15606. Investigate any mismatch.")


if __name__ == "__main__":
    main()
