"""Phase-respecting time warps with pitch- and transient-preserving audio (WSOLA)."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from common import SR, SECONDS, N_SAMPLES, FPS, clean_runs


def phase_boundaries(inhale_prob, thr=0.5):
    """Internal inhale/non-inhale boundaries (seconds) from per-frame probabilities."""
    edges = []
    for a, b in clean_runs(inhale_prob > thr, max_gap_s=0.25, min_len_s=0.25):
        edges += [a / FPS, b / FPS]
    return np.array([e for e in edges if 0.05 < e < SECONDS - 0.05])


def shifted_boundaries(b, rng):
    """Control warp: same number and lengths of segments, no longer on the breaths."""
    if len(b) == 0:
        return b
    s = np.sort((b + rng.uniform(0.5, SECONDS - 0.5)) % SECONDS)
    return s[(s > 0.05) & (s < SECONDS - 0.05)]


def make_knots(boundaries, max_factor, rng):
    """Piecewise-linear g: (input times, output times). Total duration is unchanged."""
    t_in = np.concatenate([[0.0], boundaries, [SECONDS]])
    f = np.exp(rng.uniform(-np.log(max_factor), np.log(max_factor), len(t_in) - 1))
    d = np.diff(t_in) * f
    d *= SECONDS / d.sum()
    t_out = np.concatenate([[0.0], np.cumsum(d)])
    t_out[-1] = SECONDS
    return t_in, t_out


def transient_positions(x, ratio=8.0):
    env = uniform_filter1d(np.abs(np.diff(x, prepend=x[:1])), int(0.002 * SR))
    peaks, _ = find_peaks(env, height=ratio * np.median(env) + 1e-4,
                          distance=int(0.008 * SR))
    return peaks


def wsola(x, t_in, t_out, win=128, search=40):
    hop = win // 2
    w = np.hanning(win + 1)[:-1]
    pad = win + search
    xp = np.pad(np.asarray(x, np.float64), pad)
    n = len(x)
    y, norm = np.zeros(n + 2 * win), np.zeros(n + 2 * win)
    s_in, s_out = t_in * SR, t_out * SR
    trans = transient_positions(x)
    trans_out = np.interp(trans, s_in, s_out)
    has_trans = np.zeros(len(xp), np.int64)
    has_trans[trans + pad] = 1
    cum = np.concatenate([[0], np.cumsum(has_trans)])
    prev = None
    for start in range(-hop, n, hop):                 # output frame start
        centre = start + hop
        pos = None
        if len(trans):
            k = np.argmin(np.abs(trans_out - centre))
            if abs(trans_out[k] - centre) < hop:      # frame carries a transient:
                pos = int(round(start - (trans_out[k] - trans[k])))   # copy it exactly
        if pos is None:
            pos = int(round(np.interp(centre, s_out, s_in) - hop))
            if prev is not None:
                ref = xp[prev + hop + pad: prev + hop + pad + win]
                lo = pos + pad - search
                cand = xp[lo: lo + 2 * search + win]
                if len(ref) == win and len(cand) == 2 * search + win:
                    score = np.correlate(cand, ref, "valid")
                    energy = np.convolve(cand ** 2, np.ones(win), "valid")
                    score = score / np.sqrt(energy + 1e-9)
                    a = np.arange(lo, lo + 2 * search + 1)
                    clash = (cum[a + win] - cum[a]) > 0   # would duplicate a transient
                    if not clash.all():
                        score[clash] = -np.inf
                        pos += int(np.argmax(score)) - search
        pos = int(np.clip(pos, -pad, n + pad - win))
        seg = xp[pos + pad: pos + pad + win]
        y[start + hop: start + hop + win] += seg * w
        norm[start + hop: start + hop + win] += w
        prev = pos
    return (y[hop: hop + n] / np.maximum(norm[hop: hop + n], 1e-8)).astype(np.float32)


def warp_clip(x, inhale_prob, mode, max_factor, rng):
    """mode: 'phase' or 'random'. Returns warped audio and g evaluated at each frame."""
    b = phase_boundaries(inhale_prob)
    if mode == "random":
        b = shifted_boundaries(b, rng)
    t_in, t_out = make_knots(b, max_factor, rng)
    frames = np.arange(len(inhale_prob)) / FPS
    return wsola(x, t_in, t_out), (np.interp(frames, t_in, t_out) * FPS).astype(np.float32)
