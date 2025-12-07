from pydoc import text
from unsloth import FastLanguageModel
import torch

import re
import json
import time
from datetime import datetime

from datasets import load_dataset, Dataset

from trl import GRPOConfig, GRPOTrainer

from vllm import SamplingParams

max_seq_length = 8_000 # Can increase for longer reasoning traces
lora_rank = 32 # Larger rank = smarter, but slower

"""
Initialize the model.    
"""
# "unsloth/Qwen2.5-7B-Instruct"
# "johnsnowlabs/JSL-MedLlama-3-8B-v2.0"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "johnsnowlabs/JSL-MedLlama-3-8B-v2.0",
    max_seq_length = max_seq_length,
    load_in_4bit = True, # False for LoRA 16bit
    fast_inference = False, # Enable vLLM fast inference
    max_lora_rank = lora_rank,
    gpu_memory_utilization = 0.6, # Reduce if out of memory
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ], # Remove QKVO if out of memory
    lora_alpha = lora_rank,
    use_gradient_checkpointing = "unsloth", # Enable long context finetuning
    random_state = 3407,
)


"""
Data format and reward function.
"""
DATASET_FILE = "/home/users/bh280/work_bh280/Datasets/BioStats/training_data/reasoning_prompt_dataset_E78_20_proteins_RL_selected.json"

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

# Reward functions
def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    """
    Compute the reward for the response on if the answer is correct or not.

    Args:
        prompts (List[List[Dict[str, str]]]): The input prompts.
        completions (List[List[Dict[str, str]]]): The model's responses.
        answer (List[str]): The ground truth answers.

    Returns:
        list[float]: The computed rewards.
    
    """

    responses = [completion[0]['content'] for completion in completions]
    q = prompts[0][-1]['content']
    extracted_responses = [extract_xml_answer(r) for r in responses]
    print('-'*20, f"Question:\n{q}", f"\nAnswer:\n{answer[0]}", f"\nResponse:\n{responses[0]}", f"\nExtracted:\n{extracted_responses[0]}")
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]


def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>\n.*?\n</think>\n<answer>.*?</answer>\n"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>[\s\S]*?</think>\s*<answer>\s*(.*?)\s*</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    TAG_OPEN  = r"<\s*{name}\s*>"
    TAG_CLOSE = r"</\s*{name}\s*>"
    s = text.replace("\r\n", "\n")  # normalize newlines
    count = 0.0

    # Count opens/closes in a whitespace/case-tolerant way
    think_open  = len(re.findall(TAG_OPEN.format(name="think"),  s, flags=re.I))
    think_close = len(re.findall(TAG_CLOSE.format(name="think"), s, flags=re.I))
    ans_open    = len(re.findall(TAG_OPEN.format(name="answer"), s, flags=re.I))
    ans_close   = len(re.findall(TAG_CLOSE.format(name="answer"),s, flags=re.I))

    # Award points if exactly one occurrence (independent of newlines)
    if think_open  == 1: count += 0.125
    if think_close == 1: count += 0.125
    if ans_open    == 1: count += 0.125
    if ans_close   == 1: count += 0.125

    # Penalize extra content after the last </answer> (ignore pure whitespace)
    last_close = None
    for m in re.finditer(TAG_CLOSE.format(name="answer"), s, flags=re.I):
        last_close = m
    if last_close:
        tail = s[last_close.end():]
        non_ws = len(tail.strip())
        if non_ws > 0:
            count -= non_ws * 0.001

    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]

"""
Set up training config
"""
max_prompt_length = 2_000 # Can increase for longer prompts
training_args = GRPOConfig(
    learning_rate = 8e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.01,
    warmup_ratio = 0.1,
    lr_scheduler_type = "cosine",
    optim = "paged_adamw_8bit",
    logging_steps = 10,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4, # Increase to 4 for smoother training
    num_generations = 4, # Decrease if out of memory
    max_prompt_length = max_prompt_length,
    max_completion_length = max_seq_length - max_prompt_length,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = 5_000,
    save_steps = 250,
    max_grad_norm = 0.1,
    report_to = "none", # Can use Weights & Biases
    output_dir = "/home/users/bh280/work_bh280/experiment_checkpoints/BioStats/trl_rl_E78_20_proteins_RL_selected_JSLMedLlama3_test",
)

trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        xmlcount_reward_func,
        soft_format_reward_func,
        strict_format_reward_func,
        correctness_reward_func,
    ],
    args = training_args,
    train_dataset = dataset,
)

print(f"Starting training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
trainer.train()
print(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")