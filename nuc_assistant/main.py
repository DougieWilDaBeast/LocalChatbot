"""Command-line entry point and the main conversation loop."""

import argparse
import logging
import sys
import time

import requests

from . import log as logs
from .audio import play_beep
from .config import ConfigError, load_config
from .listen import Listener
from .llm import LLMClient
from .stt import Transcriber
from .tts import Speaker
from .wakeword import WakeWordDetector

log = logging.getLogger(__name__)

# After this many failed turns in a row (e.g. the mic was unplugged), exit so
# systemd restarts the assistant, which also makes PortAudio look for devices again
MAX_FAILURES = 5
SORRY = "Sorry, I couldn't get an answer just now. Please try again."


def main():
    parser = argparse.ArgumentParser(description="NUC Offline Voice Assistant")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-wake-word", action="store_true")
    args = parser.parse_args()
    logs.setup(args.debug)

    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        sys.exit(f"[✗] {args.config} not found. Create it with: cp config.example.yaml config.yaml")
    except (ConfigError, OSError) as e:
        sys.exit(f"[✗] {args.config}: {e}")

    if args.debug:
        cfg["behaviour"]["debug_mode"] = True
    if args.no_wake_word:
        cfg["wake_word"]["enabled"] = False

    logs.setup(cfg["behaviour"]["debug_mode"])

    log.info("==============================================")
    log.info(f"  NUC Offline Voice Assistant: {cfg['assistant']['name']}")
    log.info(f"  Model: {cfg['model']['name']}")
    log.info(f"  Wake word: {'enabled' if cfg['wake_word']['enabled'] else 'disabled'}")
    log.info("==============================================")

    try:
        Assistant(cfg).run()
    except KeyboardInterrupt:
        log.info("[Shutting down]")


class Assistant:
    """Every component, and the conversation loop that joins them up."""

    def __init__(self, cfg: dict):
        self.output_device = cfg["audio"]["output_device"]
        self.follow_up = cfg["conversation"]["follow_up_seconds"]
        try:
            self.transcriber = Transcriber(cfg)
            self.llm = LLMClient(cfg)
            self.speaker = Speaker(cfg)
            self.wake_detector = WakeWordDetector(cfg)
            self.listener = Listener(cfg)

            # Signal ready
            if cfg["behaviour"]["startup_sound"]:
                self.beep(800, 0.1)
                time.sleep(0.05)
                self.beep(1000, 0.1)
        except Exception as e:
            log.debug("Startup failed", exc_info=True)
            sys.exit(f"[✗] Couldn't start: {e}")
        log.info("[Ready]")

    def beep(self, frequency: int, duration: float):
        play_beep(frequency, duration, device=self.output_device)

    def run(self):
        """Hold conversations until stopped."""
        audio = None  # a turn already heard: a barge-in or a follow-up question
        failures = 0
        while True:
            try:
                if audio is None:
                    audio = self.wait_for_turn()
                audio = self.take_turn(audio)
                failures = 0
            except KeyboardInterrupt:
                log.info("[Shutting down]")
                self.beep(400, 0.2)
                break
            except EOFError:
                # input() with nothing to read: running as a service with the wake word off
                sys.exit("[✗] No keyboard to press Enter on. Turn wake_word.enabled on to run as a service")
            except Exception as e:
                failures += 1
                log.exception(f"[Error]: {e}")
                if failures >= MAX_FAILURES:
                    sys.exit(f"[✗] {failures} errors in a row, stopping (systemd will restart it)")
                time.sleep(failures)
                audio = None

    def wait_for_turn(self):
        """Wait for the wake word, then record what the user says."""
        self.wake_detector.wait_for_wake_word()
        self.beep(1200, 0.08)  # we're listening
        log.debug("[Recording...]")
        return self.listener.record_turn()

    def take_turn(self, audio):
        """Answer one recorded turn. Returns the next turn if the user has
        already started it, or None to go back to waiting for the wake word."""
        # Keep listening while Whisper transcribes: if the user carries on
        # talking, the turn ended too early and continues. With barge-in,
        # the same monitor then listens while the reply plays.
        with self.listener.monitor() as monitor:
            text = self.transcriber.transcribe(audio)

            if monitor.heard.is_set():
                if len(audio) < self.listener.max_samples:
                    log.debug("[Still talking, listening...]")
                    return self.listener.record_turn(initial=[audio, *monitor.stop()])
                # Already at record_seconds (e.g. a TV is on): answer what we have
                monitor.heard.clear()

            if not text:
                log.debug("[No speech detected]")
                return None
            log.debug(f"[You]: {text}")

            # With barge-in, talking over the reply stops it and starts a new turn
            stop = monitor.heard if self.listener.barge_in else None
            if stop is None:
                monitor.stop()
            if not self.reply(text, stop):
                return None
            if stop is not None and stop.is_set():
                log.debug("[Interrupted, listening...]")
                self.llm.cancel()
                return self.listener.record_turn(initial=monitor.stop())

        # Follow-up window: keep listening briefly without the wake word
        if not self.follow_up:
            return None
        log.debug(f"[Listening for a follow-up ({self.follow_up}s)...]")
        return self.listener.record_turn(wait_seconds=self.follow_up)

    def reply(self, text: str, stop=None) -> bool:
        """Get the LLM's response and speak it sentence by sentence, until done
        or `stop` is set. Returns False if Ollama failed."""
        try:
            said = self.speaker.speak_stream(self.llm.chat_stream(text, stop=stop), stop=stop)
            self.llm.remember(text, " ".join(said))
            return True
        except requests.RequestException as e:
            # Ollama stopped, timed out or failed: say so rather than go quiet
            log.error(f"[Error]: no reply from Ollama: {e}")
            self.speaker.speak(SORRY)
            return False
