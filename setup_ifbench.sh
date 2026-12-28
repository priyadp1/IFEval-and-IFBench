#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/root/workspace/IFEval-and-IFBench
VENV=/venv/myenv
REPO=/root/IFBench
DATA_PATH="$WORKSPACE/data/IFBench/train.jsonl"
DRIVER_DIR=/usr/lib/x86_64-linux-gnu
CURAND_INCLUDE=/venv/main/lib/python3.12/site-packages/nvidia/curand/include
NVCC=/usr/local/cuda/bin/nvcc
mkdir -p "$WORKSPACE"

# 1. Activate environment; retain working GPU packages.
if [[ ! -f "$VENV/bin/activate" ]]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip freeze > "$WORKSPACE/requirements_before_ifbench.txt"
if ! python -m pip show vllm >/dev/null 2>&1; then
    python -m pip install vllm
fi
python -m pip install ninja packaging

# 2. Install official IFBench, pinning the NLTK version that fixes PY3_tab.
if [[ ! -d "$REPO/.git" ]]; then
    git clone https://github.com/allenai/IFBench.git "$REPO"
fi
# Protect installed GPU stack from dependency changes.
python -m pip freeze | grep -Ei '^(torch|torchvision|torchaudio|vllm|transformers|flashinfer[^=]*|triton|nvidia-[^=]*)==' > "$WORKSPACE/ifbench_gpu_constraints.txt" || true
python -m pip install -c "$WORKSPACE/ifbench_gpu_constraints.txt" -e "$REPO" 'nltk==3.9.1'

# 3. NLTK resources (must precede IFBench import).
export NLTK_DATA=/root/nltk_data
mkdir -p "$NLTK_DATA"
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python - <<'PY'
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
assert nltk.__version__ == '3.9.1'
print(nltk.data.find('tokenizers/punkt'))
print(nltk.data.find('tokenizers/punkt_tab'))
assert len(sent_tokenize('Hello world. Goodbye world.')) == 2
print(word_tokenize('Hello world.'))
from ifbench import instructions_registry
print('IFBench verifiers:', len(instructions_registry.INSTRUCTION_DICT))
PY
python -m pip check

# 4. Restore the proven CUDA library and header paths.
[[ -e "$DRIVER_DIR/libcuda.so.1" ]] || { echo 'Real CUDA driver not found'; exit 1; }
[[ -f "$CURAND_INCLUDE/curand.h" ]] || { echo 'CUDA 12 cuRAND header not found; locate with find /usr /opt /venv -name curand.h'; exit 1; }
export LD_LIBRARY_PATH="$DRIVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$CURAND_INCLUDE${CPATH:+:$CPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 5. Verify both GPUs and compiler.
nvidia-smi | tee "$WORKSPACE/ifbench_gpu_info.txt"
python - <<'PY'
import torch
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.cuda.is_available()
assert torch.cuda.device_count() >= 2
for i in range(2):
    x = torch.randn(1024, 1024, device=f'cuda:{i}')
    y = x @ x
    torch.cuda.synchronize(i)
    print('GPU passed:', i, torch.cuda.get_device_name(i))
PY
"$NVCC" --version | tee "$WORKSPACE/ifbench_cuda_info.txt"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
printf '#include <curand.h>\nint main() { return 0; }\n' > "$TMP/test.cu"
"$NVCC" -c "$TMP/test.cu" -o "$TMP/test.o"
echo 'CUDA header compilation passed'
df -h /dev/shm
free -h

# 6. Verify the exact dataset and custom scoring script.
[[ -s "$DATA_PATH" ]] || { echo "Missing dataset: $DATA_PATH (run your download_benchmark.py first)"; exit 1; }
[[ -f "$WORKSPACE/IFBench.py" ]] || { echo 'Missing workspace/IFBench.py'; exit 1; }
cd "$WORKSPACE"
python - <<'PY'
from pathlib import Path
from IFBench import load_examples, evaluate, summarize, DATA_PATH
expected = Path('/root/workspace/IFEval-and-IFBench/data/IFBench/train.jsonl')
assert Path(DATA_PATH).resolve() == expected, f'Unexpected DATA_PATH: {DATA_PATH}'
examples = load_examples(expected)
assert examples, 'Empty dataset'
for ex in examples:
    assert len(ex['instruction_id_list']) == len(ex['kwargs']) > 0
responses = {ex['prompt']: 'This is a test response. It is only a test.' for ex in examples}
for mode in ('strict', 'loose'):
    results = evaluate(examples, responses, loose=(mode == 'loose'))
    assert len(results) == len(examples)
    print(mode, summarize(results))
print('Scoring preflight passed:', len(examples), 'prompts')
PY

# 7. Save reproducibility metadata and reusable environment.
python -m pip freeze > "$WORKSPACE/requirements_ifbench_working.txt"
git -C "$REPO" rev-parse HEAD > "$WORKSPACE/ifbench_commit.txt"
sha256sum "$DATA_PATH" > "$WORKSPACE/ifbench_dataset_sha256.txt"
cat > "$WORKSPACE/ifbench_env.sh" <<'ENV'
source /venv/myenv/bin/activate
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CPATH=/venv/main/lib/python3.12/site-packages/nvidia/curand/include${CPATH:+:$CPATH}
export NLTK_DATA=/root/nltk_data
export VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV
printf '\nAll preflight checks passed.\nRun: source /root/workspace/ifbench_env.sh\nUse absolute DATA_PATH before launching from /root.\n'
