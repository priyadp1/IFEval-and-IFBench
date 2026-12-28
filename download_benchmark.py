from datasets import load_dataset
import os

out_dir_1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "IFEval")
os.makedirs(out_dir_1, exist_ok=True)
ds_1 = load_dataset("google/IFEval")
ds_2 = load_dataset("allenai/IFBench_test")   
for split, data in ds_1.items():
    data.to_json(os.path.join(out_dir_1, f"{split}.jsonl"))
out_dir_2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "IFBench")
os.makedirs(out_dir_2, exist_ok=True)
for split, data in ds_2.items():
    data.to_json(os.path.join(out_dir_2, f"{split}.jsonl"))

print(ds_1)
print(ds_2)
