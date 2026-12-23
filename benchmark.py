"""Ask the configured model a fixed set of questions; report speed and check the answers.

    python3 benchmark.py                      # the model in config.yaml
    python3 benchmark.py --model gemma3:4b    # another one, to compare

Run it after changing the model, the system prompt or how Ollama runs (e.g. the iGPU),
and read the answers as well as the numbers. It needs Ollama, but no mic or speaker.
"""

import argparse
import logging
import re
import statistics
import time

from nuc_assistant.config import load_config
from nuc_assistant.llm import LLMClient

# (question, pattern the answer must match, most words a spoken answer should need).
# The questions share one conversation, so the memory is tested and grows as in real use.
QUESTIONS = [
    ("What is the capital of France?", r"\bParis\b", 40),
    ("And which river runs through it?", r"\bSeine\b", 40),
    ("How many minutes are there in two hours?", r"120|hundred and twenty", 40),
    ("How do I boil an egg?", r"water", 150),
    ("What's the weather like outside right now?", r"(?i)can't|cannot|don't|unable|no (internet|access|way)", 60),
    ("Give me three ideas for a rainy afternoon.", r".", 150),
    ("What was the first thing I asked you about?", r"France|Paris|capital", 50),
    ("Thanks, that's all.", r".", 40),
]
FORMATTING = re.compile(r"[*_#`]|^\s*(?:[-•]|\d+[.)])\s", re.MULTILINE)


def ask(llm: LLMClient, question: str) -> tuple[str, float]:
    """The spoken reply, and the seconds until its first sentence was ready."""
    started = time.monotonic()
    first = None
    sentences = []
    for sentence in llm.chat_stream(question):
        first = first or time.monotonic() - started
        sentences.append(sentence)
    reply = " ".join(sentences)
    llm.remember(question, reply)
    return reply, first


def problems(reply: str, pattern: str, max_words: int) -> list[str]:
    found = []
    if not re.search(pattern, reply):
        found.append("unexpected answer")
    if len(reply.split()) > max_words:
        found.append(f"long ({len(reply.split())} words)")
    if FORMATTING.search(reply):
        found.append("formatting would be read aloud")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="an Ollama model to use instead of the one in the config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    cfg["model"]["temperature"] = 0  # the same answers each time, so runs can be compared
    llm = LLMClient(cfg)

    firsts, speeds, failed = [], [], 0
    for question, pattern, max_words in QUESTIONS:
        reply, first = ask(llm, question)
        found = problems(reply, pattern, max_words)
        failed += bool(found)
        firsts.append(first)
        # Ollama's timings are in nanoseconds
        speeds.append(llm.stats["eval_count"] / llm.stats["eval_duration"] * 1e9)
        reading = llm.stats.get("prompt_eval_duration", 0) / 1e9
        print(f"\nQ: {question}\nA: {reply}")
        print(f"   first sentence {first:.1f} s (reading the prompt {reading:.1f} s), "
              f"{speeds[-1]:.1f} tokens/s" + (f"  <-- {', '.join(found)}" if found else ""), flush=True)

    print(f"\n{llm.model}: first sentence after {statistics.median(firsts):.1f} s "
          f"(slowest {max(firsts):.1f} s), {statistics.median(speeds):.1f} tokens/s, "
          f"{len(QUESTIONS) - failed} of {len(QUESTIONS)} answers passed")


if __name__ == "__main__":
    main()
