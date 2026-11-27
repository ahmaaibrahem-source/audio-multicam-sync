#!/usr/bin/env python3
"""Offline test for sync_engine.py using generated audio only.

Scenario: a 3-minute "world" performance W. An external recorder captured
W[30s:150s]. Cameras captured slices of W through their own EQ and noise.
The engine must place every camera at its known offset and refuse the
unrelated clip.

Cases:
  cam1  W[50:80]  camera EQ + light noise   -> expected +20.0s
  cam2  W[5:45]   camera EQ + light noise   -> expected -25.0s (camera started
                                                   before the recorder; 15s overlap)
  cam3  W[90:115] heavy noise (hard case)   -> expected +60.0s
  other independent random signal           -> must stay UNMATCHED
"""

import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 16000
WORLD_S = 180.0
rng = np.random.default_rng(20261126)


def make_world():
    """Noise shaped like a live event: transient bursts over a music-ish bed."""
    t = np.arange(int(WORLD_S * SR)) / SR
    bed = (0.3 * np.sin(2 * np.pi * 110 * t)
           + 0.2 * np.sin(2 * np.pi * 220 * t)
           + 0.1 * np.sin(2 * np.pi * 330 * t))
    # random percussive bursts = the structure the fingerprint keys on
    bursts = np.zeros_like(t)
    for start in rng.uniform(0, WORLD_S - 0.3, 400):
        i = int(start * SR)
        n = int(rng.uniform(0.02, 0.25) * SR)
        burst = rng.standard_normal(n) * np.hanning(n)
        amp = rng.uniform(0.5, 2.0)
        bursts[i:i + n] += amp * burst[:max(0, min(n, len(t) - i))]
    hiss = 0.05 * rng.standard_normal(len(t))
    w = bed + bursts + hiss
    return (w / np.max(np.abs(w)) * 0.9).astype(np.float32)


def camera_channel(x, noise_level, seed):
    """Cheap camera mic: band-limited (300-3400 Hz) plus its own noise."""
    sos = butter(4, [300, 3400], btype="band", fs=SR, output="sos")
    y = sosfilt(sos, x)
    r = np.random.default_rng(seed)
    y = y + noise_level * r.standard_normal(len(y))
    return (y / np.max(np.abs(y)) * 0.8).astype(np.float32)


def write_wav(path, x):
    wavfile.write(path, SR, (x * 32767).astype(np.int16))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "testdata")
    os.makedirs(out, exist_ok=True)

    W = make_world()
    write_wav(f"{out}/ref.wav", W[int(30 * SR):int(150 * SR)])
    write_wav(f"{out}/cam1.wav", camera_channel(W[int(50 * SR):int(80 * SR)], 0.02, 1))
    write_wav(f"{out}/cam2.wav", camera_channel(W[int(5 * SR):int(45 * SR)], 0.02, 2))
    write_wav(f"{out}/cam3.wav", camera_channel(W[int(90 * SR):int(115 * SR)], 0.15, 3))
    other = rng.standard_normal(int(40 * SR)).astype(np.float32) * 0.3
    write_wav(f"{out}/other.wav", other)

    expected = {"cam1.wav": +20.0, "cam2.wav": -25.0, "cam3.wav": +60.0,
                "other.wav": None}

    sys.path.insert(0, here)
    import sync_engine

    ref_fp = sync_engine.fingerprint(sync_engine.load_audio(f"{out}/ref.wav"))
    print(f"{'clip':<10} {'expected':>9} {'measured':>9} {'error':>8} "
          f"{'z':>7}  decision")
    all_ok = True
    for name, want in expected.items():
        fp = sync_engine.fingerprint(sync_engine.load_audio(f"{out}/{name}"))
        off, z, ok, why = sync_engine.match(fp, ref_fp)
        if want is None:
            verdict = "PASS" if not ok else "FAIL (false match!)"
            err = "-"
        else:
            err_s = abs(off - want)
            err_frames = err_s * 25.0  # 25 fps timeline
            err = f"{err_s:.3f}s/{err_frames:.2f}f"
            verdict = "PASS" if (ok and err_frames < 1.0) else "FAIL"
            all_ok &= ok and err_frames < 1.0
        if want is None:
            all_ok &= not ok
        print(f"{name:<10} {('%+.1fs' % want) if want is not None else 'none':>9} "
              f"{off:>+8.3f}s {err:>8} {z:>7.1f}  "
              f"{'SYNCED' if ok else 'UNMATCHED'} ({why})  {verdict}")
    print("\nALL TESTS PASSED" if all_ok else "\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
