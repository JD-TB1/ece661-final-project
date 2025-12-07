#!/usr/bin/env python3
# make_reasoning_prompt_dataset_by_disease_v3.py
# This script generates a reasoning-style prompt dataset for a specific disease.
# Two protein-selection modes are supported:
#   1. "random": randomly sample NUM_PROTEINS_SAMPLE proteins.
#   2. "fixed": read a predefined protein list from a text file.
# The output is a JSON file containing {prompt, label} for each patient.

import os
import json
import pandas as pd
from typing import List
import random

# Directory containing the Olink dataset blocks and disease labels.
DATA_DIR = "/Users/jayding/Desktop/DUKE/Research/BioStats_Lynn/Reasoning_Model_New/Data/OLINK_MOCK-main"

# Number of proteins to sample when SELECTION_MODE="random".
NUM_PROTEINS_SAMPLE = 20
SELECTION_MODE = "random"          # "random" or "fixed".
PROTEIN_LIST_PATH = "selected_proteins.txt"

random.seed(42)

# Paths to the disease binary table and protein expression blocks.
BINARY_PATH = os.path.join(DATA_DIR, "binary_csv.gz")
PROTEIN_PATHS = [
    os.path.join(DATA_DIR, "xaa.gz"),
    os.path.join(DATA_DIR, "xab.gz"),
    os.path.join(DATA_DIR, "xac.gz"),
    os.path.join(DATA_DIR, "xad.gz"),
    os.path.join(DATA_DIR, "xae.gz"),
    os.path.join(DATA_DIR, "xaf.gz"),
    os.path.join(DATA_DIR, "xag.gz"),
    os.path.join(DATA_DIR, "xah.gz"),
    os.path.join(DATA_DIR, "xai.gz"),
    os.path.join(DATA_DIR, "xaj.gz"),
    os.path.join(DATA_DIR, "xaa_2.gz")
]

# Template for reasoning prompts with placeholders for patient data.
PROMPT_TEMPLATE_PATH = "/Users/jayding/Desktop/DUKE/Research/BioStats_Lynn/Reasoning_Model_New/scripts 2/reasoning_prompt_template.txt"
OUTPUT_JSON_PATH = "reasoning_prompt_dataset_R074.json"

# ICD code for the target disease.
TARGET_DISEASE = "R074"


# ---------------------------------------------------------------------
# Load disease binary labels.
# ---------------------------------------------------------------------
def load_binary_csv(path: str) -> pd.DataFrame:
    print(f"Loading disease binary table: {path}")
    return pd.read_csv(path, compression="gzip")


# ---------------------------------------------------------------------
# Load and merge Olink protein expression blocks.
# The first block contains the header; subsequent blocks have no header.
# All protein columns are coerced to numeric.
# ---------------------------------------------------------------------
def load_protein_data(paths):
    print("Loading Olink protein data blocks...")
    dfs = []
    header_cols = None

    for i, p in enumerate(paths):
        print(f"Reading {p} ...")
        if i == 0:
            df_part = pd.read_csv(p, compression="gzip")
            if "userID" not in df_part.columns:
                df_part.rename(columns={df_part.columns[0]: "userID"}, inplace=True)
            header_cols = df_part.columns
        else:
            df_part = pd.read_csv(p, compression="gzip", header=None)
            df_part.columns = header_cols

        if df_part.columns[0] != "userID":
            df_part.rename(columns={df_part.columns[0]: "userID"}, inplace=True)

        for col in df_part.columns:
            if col != "userID":
                df_part[col] = pd.to_numeric(df_part[col], errors="coerce")

        dfs.append(df_part)

    df_all = pd.concat(dfs, axis=0, ignore_index=True)
    df_all = df_all.loc[:, ~df_all.columns.duplicated()]

    bad_cols = [c for c in df_all.columns if c.startswith("Unnamed") or c.replace(".", "", 1).isdigit()]
    if bad_cols:
        df_all = df_all.drop(columns=bad_cols)

    print(f"Loaded combined protein data: {df_all.shape[0]} rows × {df_all.shape[1]} columns")
    return df_all


# ---------------------------------------------------------------------
# Main script logic.
# ---------------------------------------------------------------------
if __name__ == "__main__":
    if not os.path.exists(PROMPT_TEMPLATE_PATH):
        raise FileNotFoundError("Prompt template not found.")
    with open(PROMPT_TEMPLATE_PATH, "r") as f:
        prompt_template = f.read()

    df_patient = load_binary_csv(BINARY_PATH)
    df_protein = load_protein_data(PROTEIN_PATHS)

    # Ensure userID is present.
    if "userID" not in df_protein.columns:
        df_protein.insert(0, "userID", df_patient["userID"])

    # Build ICD-code → column-name map.
    disease_cols = df_patient.columns[1:]
    coding_map, disease_name_map = {}, {}
    for c in disease_cols:
        parts = c.split("#")
        if len(parts) >= 3:
            coding_map[parts[1].strip()] = c
            disease_name_map[parts[1].strip()] = parts[2].strip()
        elif len(parts) == 2:
            coding_map[parts[1].strip()] = c
            disease_name_map[parts[1].strip()] = parts[1].strip()

    if TARGET_DISEASE not in coding_map:
        raise ValueError(f"Disease {TARGET_DISEASE} not found.")

    target_col = coding_map[TARGET_DISEASE]
    disease_name = disease_name_map[TARGET_DISEASE]

    df_sub = df_patient.loc[~df_patient[target_col].isna(), ["userID", target_col]].copy()
    df_sub = df_sub.rename(columns={target_col: "label"})

    merged = pd.merge(df_sub, df_protein, on="userID", how="inner")

    all_proteins = [c for c in df_protein.columns if c != "userID"]

    if SELECTION_MODE == "random":
        if len(all_proteins) > NUM_PROTEINS_SAMPLE:
            SELECTED_PROTEINS = random.sample(all_proteins, NUM_PROTEINS_SAMPLE)
        else:
            SELECTED_PROTEINS = all_proteins
        with open(PROTEIN_LIST_PATH, "w") as f:
            f.write("\n".join(SELECTED_PROTEINS))

    elif SELECTION_MODE == "fixed":
        if not os.path.exists(PROTEIN_LIST_PATH):
            raise FileNotFoundError(f"Protein list file not found: {PROTEIN_LIST_PATH}")
        with open(PROTEIN_LIST_PATH, "r") as f:
            SELECTED_PROTEINS = [line.strip() for line in f if line.strip()]
    else:
        raise ValueError("SELECTION_MODE must be either 'random' or 'fixed'.")

    # Construct the dataset of prompts and labels.
    dataset = []
    for _, row in merged.iterrows():
        label = int(row["label"])
        patient_id = str(row["userID"])

        protein_lines = []
        for name in SELECTED_PROTEINS:
            val = row.get(name, None)
            if pd.isna(val):
                continue
            protein_lines.append(f"{name}: {round(float(val), 4)}")

        protein_text = "\n".join(protein_lines)

        prompt = (
            prompt_template
            .replace("{disease_code}", TARGET_DISEASE)
            .replace("{disease_name}", disease_name)
            .replace("{patient_id}", patient_id)
            .replace("{protein_data}", protein_text)
        )

        dataset.append({"prompt": prompt, "label": str(label)})

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(dataset)} samples to {OUTPUT_JSON_PATH}")
