# model/generate_data.py
import pandas as pd
import numpy as np
from pathlib import Path

R = 200  # number of rows

np.random.seed(42)

domains = ["Data Science", "Software Engineering", "UI/UX Design", "Marketing", "Management"]

def make_row():
    # features between 0-100
    math = np.random.randint(40, 100)
    programming = np.random.randint(30, 100)
    creativity = np.random.randint(20, 100)
    communication = np.random.randint(20, 100)
    management = np.random.randint(20, 100)
    problem_solving = np.random.randint(30, 100)

    # simple rule-based label assignment (for realistic synthetic mapping)
    scores = {
        "Data Science": 0.3*math + 0.4*programming + 0.3*problem_solving,
        "Software Engineering": 0.2*math + 0.5*programming + 0.3*problem_solving,
        "UI/UX Design": 0.1*creativity + 0.5*communication + 0.4*creativity,
        "Marketing": 0.2*communication + 0.6*creativity + 0.2*management,
        "Management": 0.5*management + 0.3*communication + 0.2*problem_solving
    }
    label = max(scores.items(), key=lambda kv: kv[1])[0]

    return {
        "math_score": math,
        "programming": programming,
        "creativity": creativity,
        "communication": communication,
        "management": management,
        "problem_solving": problem_solving,
        "preferred_domain": label
    }

def generate_csv(out_path="data/career_data.csv", rows=R):
    Path("data").mkdir(exist_ok=True)
    df = pd.DataFrame([make_row() for _ in range(rows)])
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic dataset to {out_path}")

if __name__ == "__main__":
    generate_csv()
