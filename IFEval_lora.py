import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import json
import re
import multiprocessing as mp

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from huggingface_hub import snapshot_download
from ifeval import Evaluator, instruction_registry, get_default_dataset

MODEL_NAME = "Qwen/Qwen3-8B"
ADAPTER_NAME = "prakhya15/qwen3-8b-chem-cpt"
ENABLE_THINKING = True
OUTPUT_DIR = "results/ifeval_qwen8b_chem_cpt"
TENSOR_PARALLEL_SIZE = 2
SEED = 42

def strip_thinking(text):
    return re.sub(r"^\s*<think>.*?</think>", "", text, count=1, flags=re.DOTALL)

def main():
    evaluator = Evaluator(instruction_registry)
    input_examples = get_default_dataset("en")
    print(f"Loaded {len(input_examples)} prompts")

    adapter_path = snapshot_download(ADAPTER_NAME)
    print(f"LoRA adapter downloaded to: {adapter_path}")

    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        seed=SEED,
        enable_lora=True,
        max_lora_rank=8,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=4096,
        repetition_penalty=1.0,
        seed=SEED,
    )
    conversations = [[{"role": "user", "content": ex.prompt}] for ex in input_examples]
    outputs = llm.chat(
    conversations,
    sampling_params,
    chat_template_kwargs={"enable_thinking": ENABLE_THINKING},
    lora_request=LoRARequest(
        "chem-cpt",
        1,
        adapter_path,
    ),
)

    assert len(outputs) == len(input_examples), "Mismatch between prompts and responses"

    raw_responses = {
        ex.prompt: out.outputs[0].text
        for ex, out in zip(input_examples, outputs)
    }
    responses = {
        prompt: strip_thinking(response)
        for prompt, response in raw_responses.items()
    }
    truncated = sum(out.outputs[0].finish_reason == "length" for out in outputs)
    if truncated:
        print(f"Warning: {truncated} responses hit the max_tokens limit")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "raw_responses.jsonl"), "w", encoding="utf-8") as f:
        for ex, out in zip(input_examples, outputs):
            f.write(json.dumps({"prompt": ex.prompt, "response": out.outputs[0].text, "finish_reason": out.outputs[0].finish_reason}, ensure_ascii=False) + "\n")

    with open(os.path.join(OUTPUT_DIR, "responses.jsonl"), "w", encoding="utf-8") as f:
        for prompt, response in responses.items():
            f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")

    report, evaluation_outputs = evaluator.evaluate(input_examples, responses)
    strict = report["eval_results_strict"]
    loose = report["eval_results_loose"]
    print(f"\n=== IFEval: {MODEL_NAME} + {ADAPTER_NAME} ===")
    print(f"Prompt-level strict-accuracy (%): {strict['prompt_accuracy'] * 100:.2f}")
    print(f"Inst-level strict-accuracy (%):   {strict['instruction_accuracy'] * 100:.2f}")
    print(f"Prompt-level loose-accuracy (%):  {loose['prompt_accuracy'] * 100:.2f}")
    print(f"Inst-level loose-accuracy (%):    {loose['instruction_accuracy'] * 100:.2f}")

    if "category_accuracy" in strict:
        print("\nInstruction-level strict accuracy by category:")
        for category, acc in sorted(strict["category_accuracy"].items()):
            print(f"  {category:24s} {acc * 100:.2f}%")

    with open(os.path.join(OUTPUT_DIR, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    config = {
    "model": MODEL_NAME,
    "adapter": ADAPTER_NAME,
    "enable_lora": True,
    "lora_rank": LORA_RANK,
    "benchmark": "IFEval",
    "language": "en",
    "enable_thinking": ENABLE_THINKING,
    "dtype": "bfloat16",
    "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
    "max_model_len": 8192,
    "max_tokens": 4096,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "seed": SEED,
    "num_prompts": len(input_examples),
    "num_truncated": truncated,
    "num_processed_responses": sum(
        raw_responses[prompt] != responses[prompt]
        for prompt in responses
    ),
}

    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"Saved responses and report to {OUTPUT_DIR}/")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()