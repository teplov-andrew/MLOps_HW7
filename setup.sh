#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

if [[ ! -x llama.cpp/build/bin/llama-server ]]; then
    if [[ ! -d llama.cpp/.git ]]; then
        git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp.git llama.cpp
    fi
    cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
        -DCMAKE_CUDA_COMPILER="${CUDACXX:-/usr/local/cuda/bin/nvcc}" -DCMAKE_BUILD_TYPE=Release
    cmake --build llama.cpp/build --target llama-server -j 8
fi

mkdir -p ollama models
archive=ollama/ollama-linux-amd64.tar.zst
if [[ ! -f ollama/.installed-v0.40.21 ]]; then
    if [[ ! -f "$archive" ]]; then
        curl -fL --retry 3 -C - -o "$archive.part" \
            https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-linux-amd64.tar.zst
        mv "$archive.part" "$archive"
    fi
    tar --zstd -xf "$archive" -C ollama
    touch ollama/.installed-v0.40.21
fi

url=https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF/resolve/182be2fd6c7bc44887d88a91cb03ff009cc9f549
for quant in Q4_K_M Q8_0; do
    file="Qwen_Qwen3.5-9B-${quant}.gguf"
    if [[ ! -s "models/$file" ]]; then
        curl -fL --retry 3 -C - -o "models/$file.part" "$url/$file"
        mv "models/$file.part" "models/$file"
    fi
done
