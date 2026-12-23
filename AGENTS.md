# LocalChatbot

A voice assistant that runs entirely on an Intel NUC (i5-1135G7, 32 GB, Ubuntu 24.04, no NVIDIA GPU):
wake word, speech to text, a local LLM through Ollama, and speech out. The [README](README.md) explains
how it works and why, and lists which file does what. It is a public portfolio project: write for a
stranger who has just cloned it, and never commit a real name, address, key or `config.yaml`.

Open work, each with a test for "done", is in [TASKS.md](TASKS.md).

## Commands

```bash
source venv/bin/activate          # made by ./setup.sh
ruff check . && pytest            # lint and unit tests: a few seconds, no mic or models needed
python3 benchmark.py              # real answers and speed from the configured model (needs Ollama)
./test_pipeline.sh                # each layer in turn with the real models (plays a sound)
python3 assistant.py --debug      # the assistant itself
```

## Rules

1. **Offline once set up.** `setup.sh` is the only thing that downloads. Nothing may need the internet,
   or send anything out, while the assistant runs.
2. **Every download is pinned** to an exact version, commit or checksum. `tests/test_pins.py` fails if
   one is loosened: fix the pin, not the test.
3. **What the user waits for is the first sentence**, not the whole reply. Measure that before and after
   anything on the path from speech to answer. The target is a 4-core CPU that writes a few words a second.
4. **Keep the start of the prompt unchanged between questions.** Ollama only skips re-reading the part that
   is the same as last time, so the system prompt and history come first and what changes goes last.
   Never put the time or anything else that varies in the system prompt.
5. **Everything the model writes gets spoken.** It goes through `clean_for_speech()`, and a failure is said
   aloud, never left as silence.
6. **A new setting goes in four places:** `config.example.yaml`, and `DEFAULTS`, `RULES` and (if it has
   limits) the range in `config.py`. A test checks that the example matches the defaults.
7. **After changing the model, the system prompt or an Ollama option, run `benchmark.py`** and read the
   answers, not only the numbers. Unit tests fake the model, so they can't see a worse answer.
8. **Say where a number was measured.** Cloud and synthetic-voice results are not NUC results; label them.

## Before merging

`ruff check .` and `pytest` pass, CI is green, and the README and HARDWARE.md match the change. When a task
is finished, remove it from TASKS.md and put what was learned in the document it belongs to.
