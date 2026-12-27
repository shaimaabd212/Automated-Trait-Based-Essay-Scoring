"""Does the website read essays the same way the notebook did? Needs a GPU.
Run from the project folder:  python app/check_app.py"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import scorer

ESSAY = """Dear Editor,

Some people worry that computers are making us lazy and lonely. I understand their concern, but I believe computers improve our lives when we use them wisely, and your readers should welcome them.

First, computers open the door to learning. A student who does not understand a math lesson can watch it again online, practice with examples, and check her answers in minutes. Adults can study a new language or gain job skills without leaving home. Knowledge that once required a long trip to a library is now available to almost anyone with a connection.

Second, computers bring people closer. My cousin lives thousands of miles away, yet we talk face to face every week. Families who once waited weeks for a letter can now share a birthday, a graduation, or a new baby as it happens. These moments keep relationships alive.

Computers also help people work and stay safe. Doctors use them to study test results, engineers use them to design stronger bridges, and weather experts use them to warn towns before dangerous storms arrive. Without this technology, many of these tasks would be slower and less accurate.

Of course, too much screen time can harm our health and take us away from the people beside us. However, the answer is not to reject computers. The answer is to set sensible limits: take breaks, exercise outdoors, and put devices away during meals. A tool is only as helpful as the habits of the person using it.

In conclusion, computers help us learn, connect, and solve serious problems. Instead of fearing them, we should teach children and adults to use them responsibly. If we do, computers will not replace real life. They will make it richer.

Sincerely,
A Concerned Reader"""

# The first 5 test essays, same split as the notebook
asap = pd.read_csv("data/training_set_rel3.tsv", sep="\t", encoding="latin-1")
asap = asap[asap.essay_set == 1]
_, test_df = train_test_split(asap, test_size=0.2, random_state=42)
notebook_emb = np.load("models/embeddings.npz")["test"]

model, tokenizer = scorer.load_model()
for i in range(5):
    a = notebook_emb[i]
    b = scorer.embed(test_df.essay.iloc[i], model, tokenizer)
    similarity = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"essay {i}: similarity = {similarity:.4f}", "OK" if similarity > 0.99 else "DIFFERENT")

print("fast:", {t: r["score"] for t, r in scorer.score_essay(ESSAY, model, tokenizer).items()})
print("slow:", scorer.slow_score(ESSAY, model, tokenizer))
