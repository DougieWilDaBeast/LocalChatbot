"""Speech-to-text with faster-whisper."""

import logging

import numpy as np
from faster_whisper import WhisperModel

log = logging.getLogger(__name__)

# The exact version of each model to use (commits of huggingface.co/Systran/faster-whisper-*),
# so an upstream change can't alter it. Any other model uses its latest version.
REVISIONS = {
    "tiny": "d90ca5fe260221311c53c58e660288d3deb8d356",
    "tiny.en": "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
    "base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    "base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
    "small": "536b0662742c02347bc0e980a01041f333bce120",
    "small.en": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    "medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
    "medium.en": "a29b04bd15381511a9af671baec01072039215e3",
}


# Whisper scores each piece of text with how likely it is that nobody spoke.
# Above this it is guessing at noise. In tests with a synthetic voice, speech it
# got right scored under 0.4, and noise it turned into words 0.57 and up.
NO_SPEECH = 0.5


class Transcriber:
    """Turns a recorded turn (16 kHz int16) into text."""

    def __init__(self, cfg: dict):
        stt = cfg["stt"]
        log.info(f"[→] Loading Whisper {stt['model']} model...")
        options = dict(device=stt["device"], compute_type=stt["compute_type"],
                       revision=REVISIONS.get(stt["model"]))
        try:
            # setup.sh downloads the model, so normally nothing leaves the machine
            self.model = WhisperModel(stt["model"], local_files_only=True, **options)
        except Exception:
            log.info(f"[→] Whisper {stt['model']} isn't downloaded yet, fetching it (needs internet once)")
            self.model = WhisperModel(stt["model"], **options)
        self.language = stt["language"]
        # Names it should expect to hear. None rather than "" when there are none
        self.hotwords = ", ".join(stt["vocabulary"]) or None
        log.info("[✓] Whisper ready")

    def transcribe(self, audio: np.ndarray) -> str:
        # faster-whisper expects float32 normalised audio
        audio_f32 = audio.astype(np.float32) / 32768.0

        segments, _ = self.model.transcribe(
            audio_f32,
            language=self.language,
            beam_size=5,
            vad_filter=True,
            hotwords=self.hotwords,
        )
        heard = []
        for s in segments:
            if s.no_speech_prob > NO_SPEECH:
                log.debug(f"[Ignored as noise]: {s.text.strip()}")
            else:
                heard.append(s.text.strip())
        return " ".join(heard).strip()
