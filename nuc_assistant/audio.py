"""Microphone recording and speaker playback."""

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000  # what the wake word, VAD, Smart Turn and Whisper models all expect


def open_mic(device, block_size: int):
    """A 16 kHz mono int16 microphone stream, to use in a `with` block and
    read `block_size` samples at a time."""
    return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                          device=device, blocksize=block_size)


def play_audio_file(filepath: str, device=None, stop=None):
    """Play a .wav file through the speaker, resampling to 48kHz for compatibility.
    If `stop` (a threading.Event) is set during playback, cut it off."""
    data, samplerate = sf.read(filepath)
    target_rate = 48000
    if samplerate != target_rate:
        # Resample using linear interpolation
        duration = len(data) / samplerate
        target_len = int(duration * target_rate)
        indices = np.linspace(0, len(data) - 1, target_len)
        if data.ndim == 1:
            data = np.interp(indices, np.arange(len(data)), data)
        else:
            data = np.column_stack([
                np.interp(indices, np.arange(len(data)), data[:, ch])
                for ch in range(data.shape[1])
            ])
        samplerate = target_rate
    sd.play(data.astype(np.float32), samplerate, device=device)
    if stop is not None and stop.wait(len(data) / samplerate):
        sd.stop()
    sd.wait()


def play_beep(frequency: int = 800, duration: float = 0.15, device=None):
    """Play a short tone to signal state changes."""
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(2 * np.pi * frequency * t) * 0.3
    fade = np.linspace(0, 1, int(sample_rate * 0.01))
    tone[:len(fade)] *= fade
    tone[-len(fade):] *= fade[::-1]
    sd.play(tone.astype(np.float32), sample_rate, device=device)
    sd.wait()
