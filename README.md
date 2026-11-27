# audio-multicam-sync

Find the time offset between a reference recording and camera clips using the audio only. Useful for lining up multicam footage with an external recorder, with no timecode and no clap.

أداة مفتوحة المصدر لمزامنة كاميرات متعددة مع تسجيل صوت خارجي باستخدام الصوت فقط، بدون تايم كود وبدون تصفيقة.

## How it works / طريقة العمل

1. `ffmpeg` decodes the audio of any media file (video is never decoded, so it is fast).
2. Each clip becomes a fingerprint: onset envelopes in 6 frequency bands at 100 frames per second. This keeps the rhythm of the sound and ignores loudness and tone, so a cheap camera mic still matches a clean recorder.
3. FFT cross-correlation finds the best offset against the reference.
4. A match is accepted only if the peak clearly stands out (z-score) and clearly beats any distant rival peak. Unrelated clips are rejected instead of guessed.

بالعربي: الأداة تحوّل صوت كل مقطع إلى "بصمة" إيقاعية، وتقارنها بالتسجيل المرجعي بالارتباط المتقاطع (FFT) لإيجاد فرق التوقيت. لا تقبل النتيجة إلا لو كانت واضحة جدًا، والمقطع غير المرتبط بالصوت يُرفض.

## Requirements / المتطلبات

- Python 3
- `numpy`
- `ffmpeg` available on your PATH
- `scipy` only for the test

## Usage / الاستخدام

```bash
python3 sync_engine.py reference.wav cam1.mp4 cam2.mp4
```

Output example:

```
SYNCED   cam1.mp4: offset +20.000s (confidence z=...) [ok]
UNMATCHED cam2.mp4: offset ... [peak does not stand out (no shared sound?)]
```

Offset convention: `offset_seconds` is where the clip's own t=0 lands on the reference timeline. `+20.0` means the clip starts 20 seconds into the reference. `-30.0` means the clip started 30 seconds before the reference did.

## Test / الاختبار

```bash
pip install numpy scipy
python3 test_engine.py
```

The test generates synthetic audio, simulates camera mics (band limit plus noise), and checks that three clips land at their known offsets within one frame at 25 fps, and that an unrelated clip is rejected.

## Limits / حدود الأداة

- It needs some shared sound between the clips and the reference.
- Very repetitive audio (a steady loop) can be ambiguous, and the tool will say so.
- It finds a constant offset. It does not correct clock drift on long recordings.

## License / الرخصة

MIT. See `LICENSE`.
