#!/usr/bin/env python3
"""
Sync engine prototype: find the time offset between a reference recording and
other clips, using audio only.

Original implementation. The approach follows the
well-known audio-fingerprint + cross-correlation technique (also documented
publicly by open-source projects); all code here is written from scratch.

Pipeline:
  1. ffmpeg decodes any media file to 16 kHz mono float PCM (audio only; the
     video stream is never decoded, which keeps this fast).
  2. Each clip's audio becomes a "fingerprint": per-frame energies in 6
     log-spaced frequency bands at 100 frames/sec, turned into onset envelopes
     (spectral flux) and normalised. This keeps the *rhythm* of the sound and
     discards loudness/tone, so a camera's cheap mic still matches a clean
     external recorder.
  3. Clip vs reference: FFT cross-correlation of the fingerprints, summed over
     bands, evaluated at every integer frame offset at once.
  4. A match is accepted only if the peak (a) stands out from the whole offset
     distribution by a z-score above MIN_Z and (b) clearly beats the best
     *distant* rival peak by ratio MIN_PEAK_RATIO (rejects repetitive audio
     that correlates in two places).

Offset convention: offset_seconds = where the clip's own t=0 lands on the
reference timeline. +20.0 means the clip starts 20 s into the reference;
-30.0 means the clip started 30 s before the reference did.
"""

import subprocess
import sys

import numpy as np

SR = 16000            # working sample rate
FPS = 100             # fingerprint frames per second
HOP = SR // FPS       # 160 samples per fingerprint frame
N_BANDS = 6
F_MIN, F_MAX = 100.0, 8000.0
MIN_Z = 8.0           # peak must be this many std-devs above the offset noise
MIN_PEAK_RATIO = 1.5  # peak must be this much stronger than any distant rival
GUARD_SEC = 2.0       # rival peaks closer than this to the main peak don't count


def load_audio(path, sr=SR):
    """Decode any media file to mono float32 at sr via ffmpeg (audio only)."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def fingerprint(x):
    """(audio) -> (N_BANDS, T) normalised onset-envelope fingerprint."""
    frames = np.lib.stride_tricks.sliding_window_view(x, HOP * 4)[::HOP]
    n_frames = frames.shape[0]
    window = np.hanning(frames.shape[1]).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1))
    freqs = np.fft.rfftfreq(frames.shape[1], 1.0 / SR)
    edges = np.logspace(np.log10(F_MIN), np.log10(F_MAX), N_BANDS + 1)
    fp = np.empty((N_BANDS, n_frames), dtype=np.float32)
    for b in range(N_BANDS):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        energy = np.log1p(spec[:, sel].sum(axis=1))
        # onset envelope: positive change only -> robust to tone/EQ differences
        flux = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
        # log compression: keeps real onsets visible above a noisy floor
        fp[b] = np.log1p(flux * 100.0)
    # light temporal smoothing: true onsets persist over a few frames,
    # uncorrelated mic noise does not
    fp = np.apply_along_axis(lambda r: np.convolve(r, np.ones(3) / 3, mode="same"), 1, fp)
    # normalise each band so loud and quiet recordings compare equally
    fp -= fp.mean(axis=1, keepdims=True)
    std = fp.std(axis=1, keepdims=True)
    fp /= np.where(std < 1e-8, 1.0, std)
    return fp


def cross_correlation(fp_a, fp_b):
    """Full correlation of two fingerprints over every frame offset.

    corr[k] = sum_t A[t] * B[t + k], so the peak k is where A's t=0 lands on
    B's timeline: +20 s means A starts 20 s into B; -30 s means A started
    30 s before B. Valid lags run from -(len(A)-1) to len(B)-1.
    """
    ta, tb = fp_a.shape[1], fp_b.shape[1]
    n = 1 << (ta + tb - 1).bit_length()
    corr = np.zeros(n, dtype=np.float64)
    for b in range(N_BANDS):
        fa = np.fft.rfft(fp_a[b], n)
        fb = np.fft.rfft(fp_b[b], n)
        corr += np.fft.irfft(np.conj(fa) * fb, n)
    # lags k in [-(ta-1), tb-1]: positives at indices 0..tb-1, negatives wrap
    offsets = np.concatenate([np.arange(0, tb), np.arange(-(ta - 1), 0)])
    values = np.concatenate([corr[:tb], corr[n - (ta - 1):]])
    return offsets, values


def match(fp_clip, fp_ref):
    """Match one clip against the reference.

    Returns (offset_seconds, z_score, accepted, reason).
    """
    offsets, values = cross_correlation(fp_clip, fp_ref)
    best = int(np.argmax(values))
    peak, k = values[best], offsets[best]

    mean = values.mean()
    std = values.std()
    z = (peak - mean) / (std + 1e-12)

    # best rival peak at a clearly different position
    distant = np.abs(offsets - k) > int(GUARD_SEC * FPS)
    rival = values[distant].max() if distant.any() else 0.0
    ratio = peak / (rival + 1e-12)

    if z < MIN_Z:
        return k / FPS, z, False, "peak does not stand out (no shared sound?)"
    if ratio < MIN_PEAK_RATIO:
        return k / FPS, z, False, "ambiguous: two plausible positions"
    return k / FPS, z, True, "ok"


def sync(ref_path, clip_paths):
    ref_fp = fingerprint(load_audio(ref_path))
    results = []
    for p in clip_paths:
        fp = fingerprint(load_audio(p))
        off, z, ok, why = match(fp, ref_fp)
        results.append({"clip": p, "offset_s": off, "z": z,
                        "accepted": ok, "reason": why})
    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: sync_engine.py REFERENCE CLIP [CLIP ...]")
        sys.exit(1)
    for r in sync(sys.argv[1], sys.argv[2:]):
        flag = "SYNCED " if r["accepted"] else "UNMATCHED"
        print(f"{flag} {r['clip']}: offset {r['offset_s']:+.3f}s "
              f"(confidence z={r['z']:.1f}) [{r['reason']}]")
