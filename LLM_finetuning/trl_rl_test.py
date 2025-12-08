from unsloth import FastLanguageModel
from peft import PeftModel
import torch

from datasets import load_dataset, Dataset

import json

from vllm import SamplingParams

max_seq_length = 30_000 # Can increase for longer reasoning traces
lora_rank = 32 # Larger rank = smarter, but slower

"""
Initialize the model.    
"""
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-Instruct",
    max_seq_length = max_seq_length,
    load_in_4bit = True, # False for LoRA 16bit
    fast_inference = True, # Enable vLLM fast inference
    max_lora_rank = lora_rank,
    gpu_memory_utilization = 0.9, # Reduce if out of memory
)


model = PeftModel.from_pretrained(model, "/home/users/bh280/work_bh280/experiment_checkpoints/BioStats/trl_rl_I10_20_proteins_new_reward_function/checkpoint-1250")
# model.load_lora_weights("./outputs/checkpoint-250")

DATASET_FILE = "/home/users/bh280/work_bh280/Datasets/BioStats/training_data/reasoning_prompt_dataset_I10_20_proteins.json"
SYSTEM_PROMPT = ""

def format_fn(x):
    return { # type: ignore
        'prompt': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': x['prompt']}
        ],
        'answer': x['label']
    }

def get_dataset(file_path = DATASET_FILE) -> Dataset:
    with open(file_path, "r") as f:
        data = json.load(f)
    ds = Dataset.from_list(data)
    ds = ds.map(format_fn, remove_columns=ds.column_names) # type: ignore
    return ds


def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()


dataset = get_dataset()

total_count = 0
correct_count = 0
for i in range(200):
    sample = dataset[i]
    prompt = sample['prompt']
    answer = sample['answer']
    
    text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=10_000,
    )

    outputs = model.fast_generate(text, sampling_params)[0].outputs[0].text
    extracted_answer = extract_xml_answer(outputs)
    if extracted_answer == answer:
        correct_count += 1
    total_count += 1
    
    print(f"current accuracy: {correct_count}/{total_count} = {correct_count/total_count:.4f}")
