#!/bin/bash
# =============================================================================
# NUC Offline Voice Assistant - Full Setup Script
# Hardware: Intel NUC i5-1135G7, 32GB RAM, Intel Iris Xe
# OS: Ubuntu 24.04 LTS
# =============================================================================

set -eo pipefail

# Work from the repo folder, wherever the script is run from
cd "$(dirname "$0")"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${GREEN}[✓]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }
info() { echo -e "${BLUE}[→]${NC} $1"; }
fail() { echo -e "${RED}[✗]${NC} $1"; exit 1; }

# fetch URL FILE SHA256: download a file and check it. It goes to FILE.part first,
# so a broken or changed download is never used. A file that already matches is kept.
fetch() {
    local url="$1" file="$2" sha256="$3"
    if echo "$sha256  $file" | sha256sum -c --status 2>/dev/null; then
        return 0
    fi
    mkdir -p "$(dirname "$file")"
    if curl -fsSL --retry 3 -o "$file.part" "$url" \
        && echo "$sha256  $file.part" | sha256sum -c --quiet; then
        mv "$file.part" "$file"
    else
        rm -f "$file.part"
        return 1
    fi
}

echo ""
echo "============================================="
echo "  NUC Offline Voice Assistant — Setup"
echo "  Intel i5-1135G7 | 32GB RAM | Iris Xe"
echo "============================================="
echo ""

# -----------------------------------------------------------------------------
# 1. System Update
# -----------------------------------------------------------------------------
info "Installing system packages..."
sudo apt-get update -qq
# pipewire-audio is Ubuntu 24.04's sound server (already there on Desktop,
# added on Server). Everything else comes as Python wheels, so no compilers.
sudo apt-get install -y \
    curl git python3 python3-pip python3-venv \
    libportaudio2 alsa-utils pipewire-audio zstd
log "System packages installed"

# -----------------------------------------------------------------------------
# 2. Ollama
# -----------------------------------------------------------------------------
# The release archive is checked and unpacked here, following Ollama's manual
# install steps, because its install.sh doesn't check what it downloads.
# To update: change the version and copy the hashes from the release's sha256sum.txt.
OLLAMA_VERSION=0.40.25
case "$(uname -m)" in
    x86_64)  OLLAMA_ARCH=amd64
             OLLAMA_SHA256=48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99 ;;
    aarch64) OLLAMA_ARCH=arm64
             OLLAMA_SHA256=cdc2e8b70f6550fc42979eafc2dc1b8d1d2ed9343f430660696bb0a81027c373 ;;
    *)       fail "No Ollama build for $(uname -m)" ;;
esac

install_ollama() {
    local tmp
    tmp=$(mktemp -d /var/tmp/ollama.XXXXXX)
    if ! fetch "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-linux-$OLLAMA_ARCH.tar.zst" \
            "$tmp/ollama.tar.zst" "$OLLAMA_SHA256"; then
        rm -rf "$tmp"
        fail "Ollama download failed, or didn't match its checksum"
    fi
    sudo systemctl stop ollama 2>/dev/null || true
    # Old libraries must not be left mixed in with the new ones
    sudo rm -rf /usr/local/lib/ollama
    zstd -dc "$tmp/ollama.tar.zst" | sudo tar --no-same-owner -xf - -C /usr/local
    rm -rf "$tmp"

    id ollama &> /dev/null || sudo useradd -r -s /bin/false -U -m -d /usr/share/ollama ollama
    # For the iGPU
    for group in render video; do
        if getent group "$group" > /dev/null; then sudo usermod -aG "$group" ollama; fi
    done
    if [ ! -f /etc/systemd/system/ollama.service ]; then
        sudo tee /etc/systemd/system/ollama.service > /dev/null <<'UNIT'
[Unit]
Description=Ollama Service
After=network-online.target

[Service]
ExecStart=/usr/local/bin/ollama serve
User=ollama
Group=ollama
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
UNIT
    fi
}

# Prints nothing if Ollama isn't installed
INSTALLED=$(ollama --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -n 1 || true)
OLLAMA_PATH=$(command -v ollama || true)
if [ -n "$INSTALLED" ] && [ "$(printf '%s\n' "$OLLAMA_VERSION" "$INSTALLED" | sort -V | tail -n 1)" = "$INSTALLED" ]; then
    log "Ollama $INSTALLED already installed"
elif [ -n "$OLLAMA_PATH" ] && [ "$OLLAMA_PATH" != /usr/local/bin/ollama ]; then
    warn "Ollama at $OLLAMA_PATH is older than $OLLAMA_VERSION. Update it the way it was installed"
else
    info "Installing Ollama $OLLAMA_VERSION (1.8 GB download)..."
    install_ollama
    log "Ollama $OLLAMA_VERSION installed"
fi

info "Starting Ollama service..."
if [ -d /run/systemd/system ]; then
    sudo systemctl daemon-reload
    sudo systemctl enable ollama
    sudo systemctl start ollama
else
    # No systemd (container, WSL without systemd): run the server in the background
    warn "systemd not running, starting 'ollama serve' in the background"
    nohup ollama serve > /tmp/ollama.log 2>&1 &
fi
for _ in $(seq 1 30); do
    curl -s http://localhost:11434/api/tags > /dev/null && break
    sleep 1
done

# Use config.yaml if it exists yet, otherwise the example
CONFIG="config.yaml"
[ -f "$CONFIG" ] || CONFIG="config.example.yaml"
MODEL=$(python3 -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['model']['name'])" "$CONFIG" 2>/dev/null \
    || echo "gemma4:e4b")

info "Pulling $MODEL model (this will take a few minutes)..."
ollama pull "$MODEL"
log "$MODEL model ready"

# For lower-spec hardware, a lighter model:
# ollama pull gemma3:4b

# -----------------------------------------------------------------------------
# 3. Python Virtual Environment
# -----------------------------------------------------------------------------
info "Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate
pip install -q -c constraints.txt --upgrade pip
log "Virtual environment created"

info "Installing Python dependencies..."
# requirements.txt pins what the assistant uses, constraints.txt what those pull in.
# openwakeword goes in with --no-deps: it asks for tflite-runtime, which has no
# Python 3.12 build (onnxruntime is used instead).
pip install -q -c constraints.txt -r <(grep -v '^openwakeword==' requirements.txt)
pip install -q --no-deps "$(grep '^openwakeword==' requirements.txt)"
log "Python dependencies installed"

# -----------------------------------------------------------------------------
# 4. Speech models, each pinned to one version and checked against its SHA-256
# -----------------------------------------------------------------------------
info "Downloading the Piper voice (en_GB-alba-medium)..."
PIPER_URL=https://huggingface.co/rhasspy/piper-voices/resolve/97f2183611472245675bc257b5849a85ad0e853e/en/en_GB/alba/medium
if fetch "$PIPER_URL/en_GB-alba-medium.onnx" models/piper/en_GB-alba-medium.onnx \
        1f9da809b6da1ef4190bb5dd6cce4f4af803274539e9cf9e0693085150bac3d7 \
    && fetch "$PIPER_URL/en_GB-alba-medium.onnx.json" models/piper/en_GB-alba-medium.onnx.json \
        ed4b1f015a8aae5eb26d4bdeed7b712c660f5698a0dd954aa6df9c8be60b900b; then
    log "Piper voice ready"
else
    warn "Piper voice download failed. The assistant won't start without it: run setup.sh again"
fi

# The wake words config.yaml can name, and the models they share. openWakeWord
# looks for them inside its own package.
info "Downloading openWakeWord models..."
OWW_URL=https://github.com/dscripka/openWakeWord/releases/download/v0.5.1
OWW_DIR=$(python3 -c "import importlib.util as u; print(u.find_spec('openwakeword').submodule_search_locations[0])")/resources/models
OWW_OK=true
while read -r sha256 name; do
    fetch "$OWW_URL/$name" "$OWW_DIR/$name" "$sha256" || OWW_OK=false
done <<'MODELS'
70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f embedding_model.onnx
ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f melspectrogram.onnx
a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28 silero_vad.onnx
94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb hey_jarvis_v0.1.onnx
6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e alexa_v0.1.onnx
c2a311e8fa1338de89c31b3b46dc4dffd4af2f9a8d6ddead48893c2d301b1f18 hey_mycroft_v0.1.onnx
5a9b3ed3be2910e35780e097905aa9f35a9c10038df47914cf2b3ec4d670f6ea hey_rhasspy_v0.1.onnx
MODELS
if $OWW_OK; then
    log "Wake word models ready"
else
    warn "openWakeWord download failed. The wake word may not work: run setup.sh again"
fi

# End-of-turn model (BSD-2-Clause, pipecat-ai/smart-turn-v3)
info "Downloading the Smart Turn model..."
if fetch "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx" \
        models/smart-turn/smart-turn-v3.2-cpu.onnx \
        2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f; then
    log "Smart Turn model ready"
else
    warn "Smart Turn download failed. The assistant will fall back to the silence timer"
fi

# Whisper goes through the assistant's own loader, which holds the pinned versions
# (nuc_assistant/stt.py)
info "Downloading the Whisper model..."
python3 -c "
import sys
from nuc_assistant.config import load_config
from nuc_assistant.stt import Transcriber
Transcriber(load_config(sys.argv[1]))
" "$CONFIG" && log "Whisper model ready" \
    || warn "Whisper download failed. Run setup.sh again with internet before going offline"

# -----------------------------------------------------------------------------
# 5. Audio device check
# -----------------------------------------------------------------------------
info "Checking audio devices..."
echo ""
echo "--- Available input devices ---"
python3 -c "
import sounddevice as sd
devices = sd.query_devices()
for i, d in enumerate(devices):
    if d['max_input_channels'] > 0:
        print(f'  [{i}] {d[\"name\"]}')
"
echo ""
echo "--- Available output devices ---"
python3 -c "
import sounddevice as sd
devices = sd.query_devices()
for i, d in enumerate(devices):
    if d['max_output_channels'] > 0:
        print(f'  [{i}] {d[\"name\"]}')
"
echo ""
if [ ! -f config.yaml ]; then
    cp config.example.yaml config.yaml
    log "Created config.yaml from config.example.yaml"
fi
warn "If the default devices are wrong, set audio.input_device / output_device in config.yaml"

# -----------------------------------------------------------------------------
# 6. Test Ollama is responding
# -----------------------------------------------------------------------------
info "Testing Ollama API..."
RESPONSE=$(curl -s http://localhost:11434/api/generate \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"Reply with just the word ready.\",\"stream\":false,\"think\":false,\"options\":{\"num_predict\":20}}" \
    | python3 -c "import sys,json; print(json.load(sys.stdin)['response'])" 2>/dev/null || echo "FAIL")

if [[ "$RESPONSE" == *"FAIL"* ]]; then
    warn "Ollama test failed — check that the service is running: sudo systemctl status ollama"
else
    log "Ollama responding: '$RESPONSE'"
fi

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
echo ""
echo "============================================="
echo "  Setup Complete"
echo "============================================="
echo ""
echo "Next steps:"
echo "  1. Edit config:        nano config.yaml"
echo "  2. Test the pipeline:  ./test_pipeline.sh"
echo "  3. Try it out:         source venv/bin/activate && python3 assistant.py --debug"
echo "  4. Install as service: sudo ./install_service.sh"
echo ""
