"""Shared constants, label parsing, frame/event helpers."""
import re
import numpy as np

SR, SECONDS, HOP = 4000, 15, 64
N_SAMPLES = SR * SECONDS
N_FRAMES = 1 + N_SAMPLES // HOP            # 938
FPS = SR / HOP
CHANNELS = ["wheeze", "crackle", "inhale"]
TAG_TO_CHANNEL = {"Wheeze": 0, "D": 1, "I": 2}
KNOWN_TAGS = {"I", "E", "Wheeze", "Rhonchi", "Stridor", "D"}


def parse_time(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def parse_labels(path):
    """Lines look like: 'D 00:00:01.250 00:00:02.100' -> [(tag, start_s, end_s)]."""
    events = []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            try:
                tag, a, b = parts[0], parse_time(parts[1]), parse_time(parts[2])
            except (IndexError, ValueError):
                raise ValueError(f"{path}:{n}: unexpected label line {line!r}")
            events.append((tag, a, b))
    return events


def events_to_frames(events):
    y = np.zeros((N_FRAMES, len(CHANNELS)), np.uint8)
    t = np.arange(N_FRAMES) / FPS
    for tag, a, b in events:
        c = TAG_TO_CHANNEL.get(tag)
        if c is not None:
            y[(t >= a) & (t < b), c] = 1
    return y


def recording_date(name):
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", name)
    if not m:
        raise ValueError(f"No recording date in file name: {name}")
    return "".join(m.groups())


def runs(mask):
    """Start/end frame indices (end exclusive) of True runs."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def clean_runs(mask, max_gap_s=0.1, min_len_s=0.05):
    merged = []
    for a, b in runs(mask):
        if merged and (a - merged[-1][1]) / FPS < max_gap_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if (b - a) / FPS >= min_len_s]


def pick_groups(order, sizes, target, chosen=()):
    """Add whole date groups until about `target` files are selected."""
    chosen = list(chosen)
    total = sum(sizes[g] for g in chosen)
    for g in order:
        if total >= 0.95 * target:
            break
        if g not in chosen and total + sizes[g] <= 1.1 * target:
            chosen.append(g)
            total += sizes[g]
    if total < 0.5 * target:                # groups too coarse for the cap
        for g in sorted((g for g in order if g not in chosen), key=sizes.get):
            chosen.append(g)
            total += sizes[g]
            if total >= target:
                break
    return chosen
