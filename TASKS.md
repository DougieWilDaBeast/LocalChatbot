# Tasks

Work that is still open, and only that. A finished task is removed, and what it taught goes in the README or
HARDWARE.md. Bigger ideas are in the README's [Roadmap](README.md#roadmap) and [Future Work](README.md#future-work).

## Needs the NUC, in this order

1. **Install from scratch.** *Why:* setup has only been run in a cloud container.
   **Done when**, on a fresh Ubuntu 24.04, `./setup.sh` finishes with no warning, `./test_pipeline.sh` passes
   every step, and after a reboot with the network unplugged the assistant answers a question.
2. **A real microphone and speaker.** *Why:* every end-to-end run so far used a synthetic voice.
   **Done when**, from across the room, 10 of 10 wake words are heard, a question with a pause in the middle is
   not cut off, talking over a reply stops it, and an hour of TV or conversation starts no reply by itself.
   Tune `wake_word.threshold`, `conversation.*` and `NO_SPEECH` in `stt.py`, and set up echo cancellation first.
3. **Baseline speed.** *Why:* the numbers in HARDWARE.md come from cloud machines.
   **Done when** the last line of `python3 benchmark.py` for `gemma4:e4b` and `gemma3:4b` is in HARDWARE.md,
   labelled as the NUC.
4. **LLM on the Iris Xe.** *Why:* the first sentence is the main wait. Try Ollama's Vulkan backend.
   **Done when** `benchmark.py` has been run with and without it, both are in HARDWARE.md, and the faster one with
   the same answers is the default. If Vulkan is no faster, OpenVINO is the next thing to try:
   [its list of tested models](https://docs.openvino.ai/2026/documentation/compatibility-and-support/supported-models.html)
   has Qwen3 4B at INT4 passing on Intel GPUs, but it would replace Ollama.
5. **Leave it running.** *Why:* slow leaks and stuck audio devices only show over time.
   **Done when** the service has run for 24 hours with a question every so often, memory use at the end is
   within 10% of the first hour, and `journalctl -u nuc-assistant -p warning` shows nothing unexplained.
6. **Demo video.** **Done when** a clip showing the wake word, a follow-up and a barge-in is linked from the README.
