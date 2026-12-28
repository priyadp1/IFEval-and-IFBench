import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import json
import re
import collections
import multiprocessing as mp
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from huggingface_hub import snapshot_download
from ifbench import instructions_registry

MODEL_NAME = "Qwen/Qwen3-8B"
ADAPTER_NAME = "prakhya15/qwen3-8b-chem-cpt"
ENABLE_THINKING = False
OUTPUT_DIR = "results/ifbench_qwen8b_chem_cpt"
DATA_PATH = "data/IFBench/train.jsonl"
TENSOR_PARALLEL_SIZE = 2
SEED = 42

def strip_thinking(text):
    return re.sub(r"^.*?</think>\s*", "", text, count=1, flags=re.DOTALL)

def load_examples(path):
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            ex["kwargs"] = [
                {k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in kw.items() if v is not None}
                for kw in ex["kwargs"]
            ]
            examples.append(ex)
    return examples

def evaluate(input_examples, responses, loose):
    results = []
    for ex in input_examples:
        response = responses.get(ex["prompt"], responses.get(ex["prompt"].strip(), ""))
        candidates = [response]
        if loose:
            lines = response.split("\n")
            remove_first = "\n".join(lines[1:]).strip()
            remove_last = "\n".join(lines[:-1]).strip()
            remove_both = "\n".join(lines[1:-1]).strip()
            candidates = [response, remove_first, remove_last, remove_both]
            candidates += [r.replace("*", "") for r in candidates]

        followed = []
        for instruction_id, kwargs in zip(ex["instruction_id_list"], ex["kwargs"]):
            instruction = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
            instruction.build_description(**kwargs)
            args = instruction.get_instruction_args()
            if args and "prompt" in args:
                instruction.build_description(prompt=ex["prompt"])
            followed.append(any(r.strip() and instruction.check_following(r) for r in candidates))

        results.append({
            "prompt": ex["prompt"],
            "response": response,
            "instruction_id_list": ex["instruction_id_list"],
            "follow_instruction_list": followed,
            "follow_all_instructions": all(followed),
        })
    return results

def summarize(results):
    category_total = collections.Counter()
    category_correct = collections.Counter()
    for r in results:
        for instruction_id, ok in zip(r["instruction_id_list"], r["follow_instruction_list"]):
            category_total[instruction_id.split(":")[0]] += 1
            category_correct[instruction_id.split(":")[0]] += ok
    return {
        "prompt_accuracy": sum(r["follow_all_instructions"] for r in results) / len(results),
        "instruction_accuracy": sum(category_correct.values()) / sum(category_total.values()),
        "category_accuracy": {c: category_correct[c] / category_total[c] for c in category_total},
    }

def main():
    input_examples = load_examples(DATA_PATH)
    print(f"Loaded {len(input_examples)} prompts")
    adapter_path = snapshot_download(ADAPTER_NAME)
    print(f"LoRA adapter downloaded to: {adapter_path}")

    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        seed=SEED,
        max_model_len=8192,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=0.9,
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
    conversations = [[{"role": "user", "content": ex["prompt"]}] for ex in input_examples]
    outputs = llm.chat(
    conversations,
    sampling_params,
    chat_template_kwargs={"enable_thinking": ENABLE_THINKING},
    lora_request=LoRARequest(
        "chem-cpt",
        1,
        adapter_path,
    ),)

    assert len(outputs) == len(input_examples), "Mismatch between prompts and responses"

    raw_responses = {
        ex["prompt"]: out.outputs[0].text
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
            f.write(json.dumps({"prompt": ex["prompt"], "response": out.outputs[0].text, "finish_reason": out.outputs[0].finish_reason}, ensure_ascii=False) + "\n")

    with open(os.path.join(OUTPUT_DIR, "responses.jsonl"), "w", encoding="utf-8") as f:
        for prompt, response in responses.items():
            f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")

    report = {}
    for mode in ["strict", "loose"]:
        results = evaluate(input_examples, responses, loose=(mode == "loose"))
        with open(os.path.join(OUTPUT_DIR, f"eval_results_{mode}.jsonl"), "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        report[f"eval_results_{mode}"] = summarize(results)

    strict = report["eval_results_strict"]
    loose = report["eval_results_loose"]
    print(f"\n=== IFBench: {MODEL_NAME} + {ADAPTER_NAME} ===")
    print(f"Prompt-level strict-accuracy (%): {strict['prompt_accuracy'] * 100:.2f}")
    print(f"Inst-level strict-accuracy (%):   {strict['instruction_accuracy'] * 100:.2f}")
    print(f"Prompt-level loose-accuracy (%):  {loose['prompt_accuracy'] * 100:.2f}")
    print(f"Inst-level loose-accuracy (%):    {loose['instruction_accuracy'] * 100:.2f}")

    print("\nInstruction-level strict accuracy by category:")
    for category, acc in sorted(strict["category_accuracy"].items()):
        print(f"  {category:24s} {acc * 100:.2f}%")

    with open(os.path.join(OUTPUT_DIR, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    config = {
         "model": MODEL_NAME,
         "adapter": ADAPTER_NAME,
         "enable_lora": True,
         "lora_rank": 8,
         "benchmark": "IFBench",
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
        "num_processed_responses": sum(raw_responses[prompt] != responses[prompt] for prompt in responses),
    }

    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"Saved responses and report to {OUTPUT_DIR}/")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
