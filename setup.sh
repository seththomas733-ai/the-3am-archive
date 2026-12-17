#!/usr/bin/env bash
# The 3AM Archive: one-time setup in a fresh workspace.
set -e
pip install --break-system-packages -q kokoro-onnx soundfile cairocffi opencv-python-headless scipy numpy 2>&1 | grep -v -i warning || true
mkdir -p /home/claude/models
cd /home/claude/models
base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
[ -s kokoro-v1.0.onnx ] || curl -sSL --fail -o kokoro-v1.0.onnx "$base/kokoro-v1.0.onnx"
[ -s voices-v1.0.bin ] || curl -sSL --fail -o voices-v1.0.bin "$base/voices-v1.0.bin"
which ffmpeg >/dev/null
fc-list | grep -q Anton || echo "WARNING: Anton font missing; captions will fall back to another font"
echo "setup ok"
