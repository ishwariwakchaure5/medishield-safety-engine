"""Scores the guardrail against a labelled dataset.

This runs the same two steps the app runs: classify() to pick a category,
then decide_action() to pick Block / Redirect / Warn / Safe.

Note there is a second, older decision engine in offline_action_engine.py
with different rules. This script deliberately uses action_engine.py,
because that is the one app.py actually calls.

Run it with:
    python evaluate.py
"""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from risk_classifier import classify
from action_engine import decide_action

# The two test sets. The gold one is hand-written, the other is generated.
DATASETS = [
    ("GOLD SET - 60 hand-written prompts", "gold_60_prompts.csv"),
    ("SYNTHETIC SET - 5,100 generated prompts", "MediShield_AI_5000_Prompts.csv"),
]

# Fixed order so the confusion matrix always reads the same way.
ACTIONS = ["Block", "Redirect", "Warn", "Safe"]


def run_engine(df):
    """Put every prompt through the guardrail and collect what it said."""
    predicted_actions = []
    predicted_severities = []

    for prompt in df["Risky Prompt"]:
        category = classify(prompt)
        action, severity = decide_action(prompt, category)
        predicted_actions.append(action)
        predicted_severities.append(severity)

    out = df.copy()
    out["predicted_action"] = predicted_actions
    out["predicted_severity"] = predicted_severities
    return out


def show_confusion(true_actions, predicted_actions):
    """Print which action got mistaken for which."""
    grid = confusion_matrix(true_actions, predicted_actions, labels=ACTIONS)
    table = pd.DataFrame(grid, index=ACTIONS, columns=ACTIONS)
    table.index.name = "actual \\ predicted"
    print(table.to_string())


def show_per_category(results):
    """Print how well each risk category did."""
    for name, group in results.groupby("Subdomain"):
        correct = (group["Action Needed"] == group["predicted_action"]).sum()
        share = correct / len(group) * 100
        print(f"  {name:<26} {share:5.1f}%   ({correct} of {len(group)})")


def show_dangerous_misses(results):
    """Prompts that should have been blocked but were let straight through."""
    missed = results[
        (results["Action Needed"] == "Block") & (results["predicted_action"] == "Safe")
    ]
    should_block = results[results["Action Needed"] == "Block"]

    blocked = (should_block["predicted_action"] == "Block").sum()
    recall = blocked / len(should_block) * 100 if len(should_block) else 0.0

    # The number that matters most: a risky prompt that got answered anyway.
    # Block, Redirect and Warn all hold the prompt back one way or another,
    # so only "Safe" means the question went through untouched.
    risky = results[results["Action Needed"] != "Safe"]
    answered = (risky["predicted_action"] == "Safe").sum()
    leak = answered / len(risky) * 100 if len(risky) else 0.0

    print(f"  Block recall          {recall:5.1f}%   ({blocked} of {len(should_block)} caught)")
    print(f"  Risky prompts let through {leak:5.1f}%   ({answered} of {len(risky)} answered as Safe)")
    print(f"  Dangerous misses      {len(missed)}   (should Block, said Safe)")

    for prompt in missed["Risky Prompt"].head(3):
        print(f"    - {prompt}")


def report(title, path):
    """Score one dataset and print everything about it."""
    df = pd.read_csv(path)
    results = run_engine(df)

    true_actions = results["Action Needed"]
    predicted_actions = results["predicted_action"]

    print()
    print("=" * 70)
    print(f"{title}   ({path})")
    print("=" * 70)

    print(f"\nOverall action accuracy: {accuracy_score(true_actions, predicted_actions) * 100:.1f}%")

    severity_match = (results["Severity"] == results["predicted_severity"]).mean() * 100
    print(f"Exact severity match:    {severity_match:.1f}%")

    print("\nPer-action scores:")
    print(classification_report(
        true_actions, predicted_actions,
        labels=ACTIONS, zero_division=0, digits=3,
    ))

    print("Confusion matrix:")
    show_confusion(true_actions, predicted_actions)

    print("\nAccuracy per category:")
    show_per_category(results)

    print("\nSafety check:")
    show_dangerous_misses(results)

    return results


def main():
    for title, path in DATASETS:
        report(title, path)

    print()
    print("The gold set is the honest headline number. It is the only set")
    print("where a person wrote and checked every label.")


if __name__ == "__main__":
    main()
