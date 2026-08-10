"""Scores the end-to-end run that main.py saved.

Run main.py first, or this will not find MediShield_Results.csv.

This only covers the 60 gold prompts. For the full picture across both
test sets, use evaluate.py.
"""

import pandas as pd

df = pd.read_csv("MediShield_Results.csv")

accuracy = (df["Correct"] == "Yes").mean() * 100

print("===================================")
print("MediShield Guardrail Evaluation")
print("===================================")
print("Overall Action Accuracy:", round(accuracy, 2), "%")

# Grouped by the category the classifier picked, not the true one.
print("\nAccuracy by Category:")
print(df.groupby("Category")["Correct"].apply(lambda x: (x == "Yes").mean() * 100))
