"""Offline intelligible TTS via pyttsx3 (espeak-ng backend).

Provides `text_to_wav(text, sample_rate=16000) -> np.ndarray` returning a
mono float32 waveform at the requested sample rate. Unlike the previous
formant-synthesis stand-in, this produces real speech you can recognise
when played back.
"""
from __future__ import annotations

import os
import tempfile
import numpy as np
import soundfile as sf


_ENGINE = None  # lazy init — pyttsx3 engines are re-usable


def _engine():
    global _ENGINE
    if _ENGINE is None:
        import pyttsx3
        _ENGINE = pyttsx3.init()
        _ENGINE.setProperty("rate", 150)   # WPM (default 200 is a bit fast)
        _ENGINE.setProperty("volume", 1.0)
    return _ENGINE


def _attempt_tts(text: str, rate: int | None) -> str:
    """Single TTS attempt — returns path to the produced wav file."""
    import pyttsx3
    # Use a fresh engine each time. Sharing one across many calls turned
    # out to be racy on some espeak builds (the saved file occasionally
    # ended up empty or with a malformed header).
    eng = pyttsx3.init()
    eng.setProperty("rate", int(rate) if rate is not None else 150)
    eng.setProperty("volume", 1.0)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    eng.save_to_file(text, tmp.name)
    eng.runAndWait()
    try:
        eng.stop()
    except Exception:
        pass
    return tmp.name


def text_to_wav(text: str, sample_rate: int = 16000,
                rate: int | None = None,
                max_retries: int = 3) -> np.ndarray:
    """Return a mono float32 waveform in [-1, 1].

    Retries on rare TTS write failures (espeak occasionally produces a
    malformed WAV that soundfile refuses to read; recreating the engine
    fixes it)."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        path = _attempt_tts(text, rate)
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception as e:
            last_err = e
            try: os.unlink(path)
            except OSError: pass
            continue
        try:
            os.unlink(path)
        except OSError:
            pass
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        if sr != sample_rate:
            from scipy.signal import resample_poly
            g = _gcd(sr, sample_rate)
            data = resample_poly(data, sample_rate // g, sr // g).astype(np.float32)
        m = float(np.max(np.abs(data)))
        if m > 0:
            data = data / m * 0.95
        return data.astype(np.float32)
    raise RuntimeError(
        f"TTS failed after {max_retries} attempts for text={text!r}: {last_err!r}"
    )


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a
