"""Checks: pitch kept, clicks neither lost nor doubled, clicks land at g(t)."""
import numpy as np
from warp import make_knots, wsola, transient_positions

rng = np.random.default_rng(1)
t = np.arange(60000) / 4000
for trial in range(5):
    t_in, t_out = make_knots(np.array([2.0, 4.5, 7.0, 9.5, 12.0]), 1.2, rng)
    tone = wsola(0.5 * np.sin(2 * np.pi * 300 * t), t_in, t_out)
    peak = np.argmax(np.abs(np.fft.rfft(tone))) / 15
    assert abs(peak - 300) < 3, f"pitch moved to {peak}"
    x = 0.001 * rng.standard_normal(60000)
    clicks = np.arange(2000, 58000, 1700)
    for c in clicks:
        x[c:c + 6] += 0.8
    y = wsola(x, t_in, t_out)
    found = np.flatnonzero(np.abs(y) > 0.3)
    groups = found[np.insert(np.diff(found) > 40, 0, True)]
    want = np.interp(clicks, t_in * 4000, t_out * 4000)
    assert len(groups) == len(clicks), f"{len(groups)} clicks, expected {len(clicks)}"
    err = np.abs(groups - want).max() / 4
    assert err < 5, f"click off by {err:.1f} ms"
    print(f"trial {trial}: tone {peak:.1f} Hz, {len(groups)} clicks, max error {err:.1f} ms")
print("OK")
