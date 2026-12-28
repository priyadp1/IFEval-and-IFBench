#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=/venv/ifeval_env
DRIVER_DIR=/usr/lib/x86_64-linux-gnu
CURAND_INCLUDE=/venv/main/lib/python3.12/site-packages/nvidia/curand/include
NVCC=/usr/local/cuda/bin/nvcc
mkdir -p "$WORKSPACE"

# 1. Activate environment; retain working GPU packages.
if [[ ! -f "$VENV/bin/activate" ]]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip freeze > "$WORKSPACE/requirements_before_ifeval.txt"
if ! python -m pip show vllm >/dev/null 2>&1; then
    python -m pip install vllm
fi
python -m pip install ninja packaging

# Refuse to downgrade NLTK in an environment containing IFBench.
if python -m pip show ifbench >/dev/null 2>&1; then
    echo 'IFBench is installed in this environment and requires newer NLTK.'
    echo 'Use a separate IFEval instance/environment to preserve both baselines.'
    exit 1
fi

# 2. Install the correct IFEval implementation and baseline NLTK version.
python -m pip freeze | grep -Ei '^(torch|torchvision|torchaudio|vllm|transformers|flashinfer[^=]*|triton|nvidia-[^=]*)==' > "$WORKSPACE/ifeval_gpu_constraints.txt" || true
python -m pip uninstall -y ifeval
python -m pip install -c "$WORKSPACE/ifeval_gpu_constraints.txt" \
    'git+https://github.com/oKatanaaa/ifeval.git' \
    'nltk==3.8.1'
python -m pip install -c "$WORKSPACE/ifeval_gpu_constraints.txt" peft

# 3. Download and verify NLTK resources before IFEval import.
export NLTK_DATA=/root/nltk_data
mkdir -p "$NLTK_DATA"
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python - <<'NLTK'
import nltk
from nltk.tokenize import sent_tokenize
assert nltk.__version__ == '3.8.1'
print(nltk.data.find('tokenizers/punkt'))
assert len(sent_tokenize('Hello world. Goodbye world.')) == 2
from ifeval import Evaluator, instruction_registry, get_default_dataset
print('IFEval import passed')
NLTK
python -m pip check

# 4. Restore the proven CUDA library and header paths.
[[ -e "$DRIVER_DIR/libcuda.so.1" ]] || { echo 'Real CUDA driver not found'; exit 1; }
[[ -f "$CURAND_INCLUDE/curand.h" ]] || { echo 'CUDA 12 cuRAND header not found; locate with find /usr /opt /venv -name curand.h'; exit 1; }
export LD_LIBRARY_PATH="$DRIVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$CURAND_INCLUDE${CPATH:+:$CPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 5. Verify both GPUs and compiler.
nvidia-smi | tee "$WORKSPACE/ifeval_gpu_info.txt"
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
"$NVCC" --version | tee "$WORKSPACE/ifeval_cuda_info.txt"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
printf '#include <curand.h>\nint main() { return 0; }\n' > "$TMP/test.cu"
"$NVCC" -c "$TMP/test.cu" -o "$TMP/test.o"
echo 'CUDA header compilation passed'
df -h /dev/shm
free -h

# 6. Verify the bundled dataset and strict/loose scoring pipeline.
python - <<'PYTEST'
from ifeval import Evaluator, instruction_registry, get_default_dataset
examples = get_default_dataset('en')
assert len(examples) == 541, f'Unexpected prompt count: {len(examples)}'
responses = {ex.prompt: 'This is a test response. It is only a test.' for ex in examples}
evaluator = Evaluator(instruction_registry)
report, outputs = evaluator.evaluate(examples, responses)
assert 'eval_results_strict' in report
assert 'eval_results_loose' in report
print('Scoring preflight passed:', len(examples), 'prompts')
PYTEST

# 7. Save reproducibility metadata and reusable environment.
python -m pip freeze > "$WORKSPACE/requirements_ifeval_working.txt"
python -m pip inspect > "$WORKSPACE/ifeval_environment_info.json"
cat > "$WORKSPACE/ifeval_env.sh" <<'ENV'
source /venv/ifeval_env/bin/activate
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CPATH=/venv/main/lib/python3.12/site-packages/nvidia/curand/include${CPATH:+:$CPATH}
export NLTK_DATA=/root/nltk_data
export VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV
printf '\nAll preflight checks passed.\nRun: source %s/ifeval_env.sh\n' "$WORKSPACE"
