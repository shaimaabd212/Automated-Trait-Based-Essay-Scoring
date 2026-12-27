"""Retrains only the fast module from the saved embeddings. No GPU needed, about 1 minute.
Run from the project folder:  python app/retrain_heads.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Same data and same split as the notebook (Steps 3 and 4)
asap = pd.read_csv("data/training_set_rel3.tsv", sep="\t", encoding="latin-1")
asap = asap[asap.essay_set == 1][["essay_id", "domain1_score"]].rename(columns={"domain1_score": "overall"})
traits = pd.read_csv("data/Prompt-1.csv")
traits.columns = [c.strip().lower().replace(" ", "_") for c in traits.columns]
df = asap.merge(traits.rename(columns={"essayid": "essay_id"}), on="essay_id")
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
fit_df, dev_df = train_test_split(train_df, test_size=0.1, random_state=42)

# 2. Train one classifier per trait (C was 0.1, which memorized the training essays)
emb = np.load("models/embeddings.npz")
saved = joblib.load("models/fast_heads.joblib")
scaler = StandardScaler().fit(emb["fit"])
heads = {}
for t in saved["heads"]:
    heads[t] = LogisticRegression(C=0.001, max_iter=2000).fit(scaler.transform(emb["fit"]), fit_df[t])

    # 3. Score = average of all possible scores, weighted by their probability
    probs = heads[t].predict_proba(scaler.transform(emb["test"]))
    pred = np.rint(probs @ heads[t].classes_).astype(int)
    print(f"{t:18s} test QWK = {cohen_kappa_score(test_df[t], pred, weights='quadratic'):.3f}")

# 4. Save (the old file is kept as a backup)
joblib.dump(saved, "models/fast_heads_old.joblib")
saved.update(scaler=scaler, heads=heads)
joblib.dump(saved, "models/fast_heads.joblib")
