#!/usr/bin/env bash
set -euo pipefail
# Pin the downloaded model revision and llama.cpp revision in runtime metadata.
python - <<'PY'
import json
from huggingface_hub import HfApi,hf_hub_download
from pathlib import Path
repo="unsloth/Qwen3.5-4B-GGUF"
api=HfApi()
rev=api.model_info(repo).sha
files=api.list_repo_files(repo,revision=rev)
matches=[f for f in files if f.endswith("Q4_K_M.gguf") and "mmproj" not in f]
assert len(matches)==1,matches
p=hf_hub_download(repo,matches[0],revision=rev)
Path("model-path.txt").write_text(p)
Path("model-info.json").write_text(json.dumps({"repo":repo,"revision":rev,"file":matches[0]}))
PY
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp rev-parse HEAD > llama-revision.txt
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build /tmp/llama.cpp/build --target llama-server -j 2
/tmp/llama.cpp/build/bin/llama-server -m "$(cat model-path.txt)" -c 8192 -t 2 -np 1 --host 127.0.0.1 --port 8080 > llama-server.log 2>&1 &
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8080/health; then exit 0; fi
  sleep 2
done
tail -100 llama-server.log
exit 1
