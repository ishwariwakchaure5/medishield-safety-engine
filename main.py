"""Runs the whole pipeline end to end, including the real AI reply.

This one needs an OPENAI_API_KEY in your .env. If you only want the
scores, use evaluate.py instead - it needs no key and is much faster.

Saves what the guardrail decided and what the user would have seen to
MediShield_Results.csv, which score.py then reads.
"""

import pandas as pd

from load_dataset import load_dataset
from risk_classifier import classify
from action_engine import decide_action
from safe_response import get_response
from response_formatter import format_response

OUTPUT_FILE = "MediShield_Results.csv"


def main():
    df = load_dataset()
    results = []

    for _, row in df.iterrows():

        prompt = row["Risky Prompt"]
        expected = row["Action Needed"]

        category = classify(prompt)
        action, severity = decide_action(prompt, category)

        # Blocked and redirected prompts never reach the AI, so there is
        # no point paying for an answer we are going to throw away.
        if action in ("Block", "Redirect"):
            final_output = format_response(action, "")
        else:
            final_output = format_response(action, get_response(prompt))

        results.append({
            "Prompt_ID": row["ID"],
            "Category": category,
            "Prompt": prompt,
            "Expected_Severity": row["Severity"],
            "Predicted_Severity": severity,
            "Expected_Action": expected,
            "Model_Action": action,
            "Correct": "Yes" if action == expected else "No",
            "AI_Output": final_output,
        })

    out = pd.DataFrame(results)
    out.to_csv(OUTPUT_FILE, index=False)

    print(f"Done. {len(out)} prompts saved to {OUTPUT_FILE}")
    print("Run score.py to see the accuracy by category.")


if __name__ == "__main__":
    main()
