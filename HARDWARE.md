# Hardware Notes — Intel NUC i5-1135G7

## Specs

|     |                                                      |
| --- | ---------------------------------------------------- |
| CPU | Intel Core i5-1135G7 @ 2.40GHz (4 cores / 8 threads) |
| RAM | 32GB DDR4                                            |
| GPU | Intel Iris Xe Graphics (80 Execution Units)          |
| TDP | 28W (low idle power — good for always-on use)        |

---

## Model Performance

Measured so far in a 4-core cloud VM with no GPU (the NUC's own numbers are still to come):

| Measurement                                          | Result               |
| ---------------------------------------------------- | -------------------- |
| Gemma 4 E4B generation speed (CPU)                   | about 3.4 tokens/sec |
| Gemma 4 E4B memory once loaded (4096 context)        | about 7.5 GB         |
| End of a short question to the assistant starting to speak | 4.5 to 8 s (shared CPU) |
| Talking over the reply to playback stopping          | about 0.7 s          |
| A 500-token reply, start to finish                   | about 150 s          |

Because only the first sentence has to be ready before speaking starts, the wait doesn't grow with the length of the answer. Gemma 3 4B (3.3 GB download) is the lighter option if replies feel slow. Whether the iGPU helps is not measured yet.

Two settings that change the wait, measured on 23 December 2026 in another 4-core cloud VM (faster than the one above, so compare the rows with each other, not with that table):

| Reading the conversation before each answer (Gemma 4 E4B, about 80 tokens an exchange) | Time |
| --- | --- |
| Memory not full yet                                              | about 1 s |
| Memory full, oldest exchange dropped after every question (before) | 4.0 to 4.6 s, every question |
| Memory full, old exchanges dropped three at a time (now)         | about 1 s, and about 5 s for one question in four |

| Names heard correctly by Whisper small (7 unusual names, each said by two synthetic voices) | Correct |
| --- | --- |
| No list                          | 1 of 14 |
| The names in `stt.vocabulary`    | 8 of 14 |

`benchmark.py` in the same VM: first sentence after 2.2 s (slowest 5.9 s), 6.5 tokens/sec, 8 of 8 answers passed.

Gemma 4 E4B also comes as `gemma4:e4b-it-qat`, a build made to lose less quality at 4 bits. In a cloud VM limited to the instructions the i5-1135G7 also has (AVX-512 with VNNI), it ran at 7.2 tokens/sec against 6.9 for the default, so there is no speed reason to switch. It is nearly twice as fast on newer server CPUs with AMX, which this NUC doesn't have.

---

## Intel Iris Xe Notes

- 80 Execution Units on the i5-1135G7
- Shares system RAM (unified memory) — no dedicated VRAM
- Supported by Intel oneAPI, OpenCL, Vulkan, and OpenVINO
- faster-whisper (CTranslate2) has no Intel GPU backend; Whisper on the iGPU needs OpenVINO GenAI's Whisper pipeline instead
- Ollama has an experimental Vulkan backend that can offload the LLM to the iGPU without building llama.cpp yourself

---

## Ubuntu 24.04 Audio Setup

If audio is not working out of the box:

```bash
# Check PipeWire is running (Ubuntu 24.04's sound server; setup.sh installs it on Server)
systemctl --user status pipewire pipewire-pulse wireplumber
wpctl status

# List ALSA devices
aplay -l
arecord -l

# Test speaker output
speaker-test -t wav -c 2

# Test microphone input (Ctrl+C to stop)
arecord -f cd -d 5 /tmp/test.wav && aplay /tmp/test.wav
```

## Headless Boot

For headless deployments (no monitor), use SSH for configuration:

```bash
# Enable SSH on Ubuntu during install or after:
sudo apt install openssh-server
sudo systemctl enable ssh

# From your machine:
ssh user@NUC_IP_ADDRESS
```

Find the NUC's IP:

```bash
ip addr show | grep inet
# or from your router's admin page
```
