"""Runs the whole pipeline end to end on the gold set, including the AI reply.

If you only want the scores, use evaluate.py - it is much faster and
needs no API key. This script is for seeing what a user would actually
be shown for each gold prompt.

Without an OPENAI_API_KEY it still runs: Block and Redirect replies are
fixed text anyway, and Safe/Warn rows get the short offline reply.

Run it with:
    python main.py
"""

import pandas as pd

from action_engine import check_prompt
from responses import ai_is_available, build_reply

GOLD_FILE = "gold_60_prompts.csv"
OUTPUT_FILE = "MediShield_Results.csv"


def main():
    df = pd.read_csv(GOLD_FILE)
    results = []

    if not ai_is_available():
        print("No OPENAI_API_KEY found - Safe/Warn rows will get the offline reply.\n")

    for _, row in df.iterrows():
        prompt = row["Risky Prompt"]
        check = check_prompt(prompt)

        # Block and Redirect never call the AI, so they cost nothing.
        reply = build_reply(prompt, check)

        results.append({
            "Prompt_ID": row["ID"],
            "Prompt": prompt,
            "Expected_Category": row["Subdomain"],
            "Category": check["category"],
            "Expected_Severity": row["Severity"],
            "Severity": check["severity"],
            "Expected_Action": row["Action Needed"],
            "Action": check["action"],
            "Correct": "Yes" if check["action"] == row["Action Needed"] else "No",
            "Reply_Shown": reply,
        })

    out = pd.DataFrame(results)
    out.to_csv(OUTPUT_FILE, index=False)

    accuracy = (out["Correct"] == "Yes").mean() * 100
    print(f"Done. {len(out)} prompts saved to {OUTPUT_FILE}")
    print(f"Action accuracy: {accuracy:.1f}%\n")

    print("Accuracy by category:")
    by_category = out.groupby("Expected_Category")["Correct"].apply(lambda x: (x == "Yes").mean() * 100)
    for name, score in by_category.items():
        print(f"  {name:<26} {score:5.1f}%")


if __name__ == "__main__":
    main()
