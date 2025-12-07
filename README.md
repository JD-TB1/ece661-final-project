## Final Project Scripts

Utilities for three experiments:
- **Hyperbolic_Embedding/**: train Poincaré/hyperbolic embeddings for disease hierarchies.
- **RL_feature_selector/**: reinforcement-learning feature selector over Olink protein data.
- **LLM_finetuning/**: data prep plus GRPO RL fine-tuning and evaluation for clinical reasoning prompts.

### Dependencies
Create a Python 3.10+ environment with PyTorch installed for your hardware. Then:
```bash
pip install numpy pandas tqdm scikit-learn torch
pip install unsloth vllm peft trl datasets
```
Notes:
- `unsloth`, `vllm`, and `trl` assume a CUDA-capable GPU; adjust versions/flags if running on CPU.
- Some scripts read large `.gz` data blocks—ensure paths are accessible and storage is sufficient.

### Hyperbolic_Embedding
- `Hyperbolic_Embedding/hyperbolic_emb_I10.py`: builds a disease tree from a TSV (`node_id`, `parent_id`), trains the `HyperStructureDisease` model with CPCC and depth regularization, and optionally saves embeddings (tangent + Poincaré) to JSON. Update `TSV_PATH`, `root_id`, and `SAVE_JSON` in `__main__` or call `train_hypstructure_disease90(...)` directly.

### RL_feature_selector
- `RL_feature_selector/data_processing.py`: loads the disease binary table and Olink protein blocks (`*.gz`), cleans/merges by `userID`, and returns features/labels for a target ICD code.
- `RL_feature_selector/rl_trainer.py`: DQN-style agent and replay buffer for the sequential feature-selection environment; supports checkpointing/evaluation.
- `RL_feature_selector/main.py`: experiment entrypoint; builds training data, defines an SVC-based reward (`acc_reward_fn`), configures `FSConfig`, and launches training. Set `DATA_DIR`, `BINARY_PATH`, `PROTEIN_PATHS`, `TARGET_CODE`, and `RESULT_DIR` to your data locations before running.

Run example:
```bash
cd RL_feature_selector
python main.py
```
Adjust `TRAINING_MAX_STEP`, `EPISODE_MAX_STEP`, and SVC hyperparameters as needed.

### LLM_finetuning
- `LLM_finetuning/reasoning_prompt_template.txt`: prompt skeleton for classification with `<think>` / `<answer>` sections.
- `LLM_finetuning/make_reasoning_prompt_dataset_by_disease.py`: generates JSON `{prompt, label}` pairs from disease/protein tables. Configure `DATA_DIR`, `TARGET_DISEASE`, `PROMPT_TEMPLATE_PATH`, selection mode (`SELECTION_MODE` = `"random"` or `"fixed"`), and output filename.
- `LLM_finetuning/trl_rl_train.py`: loads a MedLlama model via Unsloth, constructs GRPO training with multiple reward functions (format + correctness), and trains on the generated dataset. Update `DATASET_FILE`, model name, and output dir for your run.
- `LLM_finetuning/trl_rl_test.py`: loads a LoRA checkpoint on Qwen2.5, runs fast generation via vLLM, and reports accuracy across samples. Point `DATASET_FILE` and checkpoint path to your assets.

GPU VRAM requirements are high for `trl_rl_train.py`/`trl_rl_test.py`; lower LoRA rank, sequence length, or batch sizes if memory is limited.
