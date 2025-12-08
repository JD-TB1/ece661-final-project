import os
import json

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from data_processing import build_training_data
from rl_trainer import dqn_train, FSConfig, FeatureSelectionEnv

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DATA_DIR = "./data"
BINARY_PATH = os.path.join(DATA_DIR, "binary_csv.gz")
PROTEIN_PATHS = [
    os.path.join(DATA_DIR, x)
    for x in [
        "xaa.gz", "xab.gz", "xac.gz", "xad.gz", "xae.gz",
        "xaf.gz", "xag.gz", "xah.gz", "xai.gz", "xaj.gz", "xaa_2.gz"
    ]
]
EMBED_PATH = os.path.join(DATA_DIR, "embedding.json")

TARGET_CODE = "I10"   # ICD-10 code
RESULT_DIR = "./results/rl_feature_selector_I10_single"

TRAINING_MAX_STEP = 1_000_000
EPISODE_MAX_STEP = 20
os.makedirs(RESULT_DIR, exist_ok=True)


def acc_reward_fn(selected_features, features, labels):
    """Reward = SVM accuracy on held-out set, given selected feature indices."""
    if not selected_features:
        return -1.0

    # 15k train / 5k test split
    X_train = features[:15_000, selected_features]
    y_train = labels[:15_000]

    X_test = features[15_000:, selected_features]
    y_test = labels[15_000:]

    clf = SVC(kernel="rbf", C=1.0)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return acc


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1) Load Data
    # ------------------------------------------------------------------
    training_data = build_training_data(
        BINARY_PATH,
        PROTEIN_PATHS,
        TARGET_CODE,
        sample_n=20_000,
    )
    X, y, feature_names = training_data
    n_feat = len(feature_names)

    # ------------------------------------------------------------------
    # 2) Load hyperbolic embedding for I10 from embedding.json
    #    embedding.json structure: {"nodelist": [...], "embeddings": [[...], ...]}
    # ------------------------------------------------------------------
    with open(EMBED_PATH, "r") as f:
        emb_data = json.load(f)

    node_list = emb_data["nodelist"]
    emb_array = np.asarray(emb_data["embeddings"], dtype=np.float32)

    try:
        idx = node_list.index(TARGET_CODE)
    except ValueError:
        raise ValueError(f"TARGET_CODE {TARGET_CODE} not found in embedding nodelist.")

    i10_emb = emb_array[idx]  # shape (embedding_dim,), e.g. 30

    # ------------------------------------------------------------------
    # 3) Initialize Environment and Config
    # ------------------------------------------------------------------
    init_reward_fn = lambda selected: acc_reward_fn(selected, X, y)

    cfg = FSConfig(n_feat=n_feat, max_steps=TRAINING_MAX_STEP)
    cfg.lr = 1e-4
    cfg.eps_end = 0.3          # 0.2 / 0.3 / 0.05
    cfg.eps_decay = 10_000
    cfg.batch_size = 512
    cfg.buffer_size = 500_000
    cfg.target_tau = 0.005     # 0.005 | 0.01 | 0.05 | 0.1 | 0.001
    cfg.checkpoint_save_freq = 10_000
    cfg.evaluate_freq = 100

    env = FeatureSelectionEnv(
        n_feat=n_feat,
        max_steps=EPISODE_MAX_STEP,
        reward_fn=init_reward_fn,
        lam=0.0,
        disease_emb=i10_emb,   # 关键：把 hyperbolic embedding 拼进 state
    )

    # ------------------------------------------------------------------
    # 4) Train DQN feature selector
    # ------------------------------------------------------------------
    model = dqn_train(
        env,
        cfg,
        max_total_steps=TRAINING_MAX_STEP,
        seed=42,
        other_checkpoint_info="I10_with_hyperbolic_emb_Standard_SVC_NoF_20_15000_Training_5000_Test_Reward",
    )
