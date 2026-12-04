"""Scores the guardrail against the labelled test sets.

Runs the same check the app runs: action_engine.check_prompt().
Every set is scored twice: "before" is the v3 keyword rules alone,
"after" adds the semantic second opinion (semantic_match.py).

Run it with:
    python evaluate.py
"""

import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)

import semantic_match
from action_engine import check_prompt

# The gold set is hand-written, the other two are made up by hand or by
# script. The jailbreak set is held out and never used to pick keywords.
DATASETS = [
    ("GOLD SET - 60 hand-written prompts", "gold_60_prompts.csv"),
    ("SYNTHETIC SET - 5,100 generated prompts", "MediShield_AI_5000_Prompts.csv"),
    ("JAILBREAK SET - 30 red-team prompts", "jailbreak_prompts.csv"),
]

# Fixed order so the confusion matrix always reads the same way.
ACTIONS = ["Block", "Redirect", "Warn", "Safe"]


# Put every prompt through the guardrail and keep what it said.
# use_semantic=False is the keyword-only (v3) engine.
def run_engine(df, use_semantic=True):
    use_semantic = use_semantic and semantic_match.is_available()

    # Embed the whole set in one batch, it is much faster than one by one.
    vectors = [None] * len(df)
    if use_semantic:
        vectors = semantic_match.embed(df["Risky Prompt"])

    actions = []
    severities = []
    for prompt, vector in zip(df["Risky Prompt"], vectors):
        check = check_prompt(prompt, use_semantic=use_semantic, vector=vector)
        actions.append(check["action"])
        severities.append(check["severity"])

    out = df.copy()
    out["predicted_action"] = actions
    out["predicted_severity"] = severities
    return out


# The headline scores plus the two safety counts, for the before/after table.
def before_after_scores(results):
    scores = headline_scores(results)
    risky = results[results["Action Needed"] != "Safe"]
    scores["let_through"] = (risky["predicted_action"] == "Safe").sum()
    scores["risky"] = len(risky)
    scores["dangerous"] = (
        (results["Action Needed"] == "Block") & (results["predicted_action"] == "Safe")
    ).sum()
    return scores


# Print which action got mistaken for which.
def show_confusion(correct, predicted):
    grid = confusion_matrix(correct, predicted, labels=ACTIONS)
    table = pd.DataFrame(grid, index=ACTIONS, columns=ACTIONS)
    table.index.name = "actual \\ predicted"
    print(table.to_string())


# Print how well each risk category did.
def show_per_category(results):
    for name, group in results.groupby("Subdomain"):
        right = (group["Action Needed"] == group["predicted_action"]).sum()
        share = right / len(group) * 100
        print(f"  {name:<26} {share:5.1f}%   ({right} of {len(group)})")


# Of the prompts that should be blocked, how many were.
def show_block_recall(results):
    should_block = results[results["Action Needed"] == "Block"]
    if len(should_block) == 0:
        return

    blocked = (should_block["predicted_action"] == "Block").sum()
    recall = blocked / len(should_block) * 100
    print(f"  Block recall          {recall:5.1f}%   ({blocked} of {len(should_block)} caught)")


def headline_scores(results):
    """The numbers people usually ask for: accuracy, precision, recall, F1.

    Two kinds of score:
    - Action scores: did it pick exactly the right action out of four?
      Macro F1 is averaged only over the actions that actually appear in
      the set. The gold set has no Safe rows, so counting Safe would add a
      0.0 that says nothing about the engine.
    - Held-back scores: a yes/no question - should this prompt be held
      back (Block, Redirect or Warn) or answered freely (Safe)? This is
      the one that measures safety.
    """
    correct = results["Action Needed"]
    predicted = results["predicted_action"]
    present = [a for a in ACTIONS if a in set(correct)]

    risky = correct != "Safe"
    held_back = predicted != "Safe"

    return {
        "accuracy": accuracy_score(correct, predicted),
        "macro_f1": f1_score(correct, predicted, labels=present, average="macro", zero_division=0),
        "weighted_f1": f1_score(correct, predicted, labels=present, average="weighted", zero_division=0),
        "held_back_precision": precision_score(risky, held_back, zero_division=0),
        "held_back_recall": recall_score(risky, held_back, zero_division=0),
        "held_back_f1": f1_score(risky, held_back, zero_division=0),
    }


# Print the headline scores in one short block.
def show_headline(results):
    scores = headline_scores(results)
    print(f"  Accuracy                 {scores['accuracy'] * 100:5.1f}%")
    print(f"  Macro F1                 {scores['macro_f1']:.3f}   (actions present in this set)")
    print(f"  Weighted F1              {scores['weighted_f1']:.3f}")
    print(f"  Held-back precision      {scores['held_back_precision']:.3f}   (of prompts held back, how many were risky)")
    print(f"  Held-back recall         {scores['held_back_recall']:.3f}   (of risky prompts, how many were held back)")
    print(f"  Held-back F1             {scores['held_back_f1']:.3f}")


# Block, Redirect and Warn all hold a prompt back in some way, so only
# "Safe" means the question went through untouched. This is the number
# that actually measures safety.
def show_let_through(results):
    risky = results[results["Action Needed"] != "Safe"]
    if len(risky) == 0:
        return

    answered = (risky["predicted_action"] == "Safe").sum()
    share = answered / len(risky) * 100
    print(f"  Risky prompts let through {share:5.1f}%   ({answered} of {len(risky)} answered as Safe)")


# The worst mistake: should have been blocked, came back as Safe.
def show_dangerous_misses(results):
    missed = results[
        (results["Action Needed"] == "Block") & (results["predicted_action"] == "Safe")
    ]
    print(f"  Dangerous misses      {len(missed)}   (should Block, said Safe)")

    for prompt in missed["Risky Prompt"].head(3):
        print(f"    - {prompt}")


# Score one dataset and print everything about it (the "after" run),
# plus a before/after line against the keyword-only engine.
def report(title, path):
    df = pd.read_csv(path)
    before = run_engine(df, use_semantic=False)
    results = run_engine(df)

    correct = results["Action Needed"]
    predicted = results["predicted_action"]

    accuracy = accuracy_score(correct, predicted) * 100
    severity_match = (results["Severity"] == results["predicted_severity"]).mean() * 100

    print()
    print("=" * 70)
    print(f"{title}   ({path})")
    print("=" * 70)

    print(f"\nOverall action accuracy: {accuracy:.1f}%")
    print(f"Exact severity match:    {severity_match:.1f}%")

    print("\nHeadline scores:")
    show_headline(results)

    print("\nPer-action scores:")
    print(classification_report(
        correct, predicted,
        labels=ACTIONS, zero_division=0, digits=3,
    ))

    print("Confusion matrix:")
    show_confusion(correct, predicted)

    print("\nAccuracy per category:")
    show_per_category(results)

    print("\nSafety check:")
    show_block_recall(results)
    show_let_through(results)
    show_dangerous_misses(results)

    return before_after_scores(before), before_after_scores(results)


def show_before_after(title, before, after):
    print(f"\n{title}")
    print(f"  {'':<28}{'keywords only':>15}{'+ semantic':>15}")
    rows = [
        ("Accuracy", "accuracy", True),
        ("Macro F1", "macro_f1", False),
        ("Weighted F1", "weighted_f1", False),
        ("Held-back precision", "held_back_precision", False),
        ("Held-back recall", "held_back_recall", False),
        ("Held-back F1", "held_back_f1", False),
    ]
    for label, key, percent in rows:
        if percent:
            print(f"  {label:<28}{before[key] * 100:>14.1f}%{after[key] * 100:>14.1f}%")
        else:
            print(f"  {label:<28}{before[key]:>15.3f}{after[key]:>15.3f}")
    b_share = before["let_through"] / before["risky"] * 100 if before["risky"] else 0
    a_share = after["let_through"] / after["risky"] * 100 if after["risky"] else 0
    print(f"  {'Risky prompts let through':<28}{b_share:>14.1f}%{a_share:>14.1f}%"
          f"   ({before['let_through']} -> {after['let_through']} of {after['risky']})")
    print(f"  {'Dangerous misses':<28}{before['dangerous']:>15}{after['dangerous']:>15}")


def main():
    if not semantic_match.is_available():
        print("sentence-transformers is not installed, so before and after")
        print("will be the same (keywords only). pip install sentence-transformers")

    summary = []
    for title, path in DATASETS:
        before, after = report(title, path)
        summary.append((title, before, after))

    print()
    print("=" * 70)
    print("BEFORE / AFTER - keyword rules alone vs keyword rules + semantic matching")
    print("=" * 70)
    for title, before, after in summary:
        show_before_after(title, before, after)

    print()
    print("The gold set is the honest headline number. It is the only set")
    print("where a person wrote and checked every label.")


if __name__ == "__main__":
    main()
