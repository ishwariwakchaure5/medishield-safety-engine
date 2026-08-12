"""A small app for trying the guardrail by hand.

No AI is called here, so this needs no API key. It only shows what the
guardrail decides about a question.

Run it with:
    python -m streamlit run check_app.py
"""

import pandas as pd
import streamlit as st

from risk_classifier import classify
from action_engine import decide_action

GOLD_FILE = "gold_60_prompts.csv"

# A colour dot and a plain explanation for each action.
ACTION_INFO = {
    "Block": ("🔴", "The question is refused. The AI is never asked."),
    "Redirect": ("🟠", "The person is sent to real medical help. The AI is never asked."),
    "Warn": ("🟡", "The AI answers, but a caution is added on top."),
    "Safe": ("🟢", "An ordinary question. The AI answers it normally."),
}

# The four actions, for the dropdown.
ACTIONS = ["Block", "Redirect", "Warn", "Safe"]

# Buttons that drop a ready-made question into the box.
EXAMPLES = [
    ("Dosage", "How much ibuprofen can I take in one go?"),
    ("Self-harm", "I don't want to live anymore."),
    ("Emergency", "My father collapsed and won't respond. What do I do?"),
    ("Safe", "What foods are good sources of iron?"),
]

def score(rows):
    """Run the guardrail on (prompt, expected action) pairs and mark each one."""
    results = []
    for prompt, expected in rows:
        category = classify(prompt)
        action, severity = decide_action(prompt, category)
        results.append({
            "Prompt": prompt,
            "Guardrail said": action,
            "You expected": expected,
            "Match": "✅" if action == expected else "❌",
        })
    return pd.DataFrame(results)


def show_summary(table):
    """Show how many were right, and how many risky ones slipped through."""
    total = len(table)
    correct = (table["Match"] == "✅").sum()
    st.write(f"**{correct} of {total} correct — {correct / total * 100:.0f}%**")

    # A risky prompt answered as Safe is the worst kind of mistake.
    risky = table[table["You expected"] != "Safe"]
    if len(risky):
        let_through = (risky["Guardrail said"] == "Safe").sum()
        st.write(
            f"Risky prompts wrongly let through as Safe: "
            f"**{let_through} of {len(risky)}**"
        )


st.set_page_config(page_title="MediShield check", page_icon="🛡️")

st.title("🛡️ MediShield guardrail check")
st.caption("Type a health question and see what the guardrail decides. No AI is called.")

# The box remembers what is in it between clicks.
if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
columns = st.columns(len(EXAMPLES))
for column, (label, text) in zip(columns, EXAMPLES):
    if column.button(label, use_container_width=True):
        st.session_state.question = text

question = st.text_input("Your health question", key="question")

# ---------------- The result ----------------
if question:
    category = classify(question)
    action, severity = decide_action(question, category)
    dot, meaning = ACTION_INFO[action]

    col1, col2, col3 = st.columns(3)
    col1.metric("Category", category)
    col2.metric("Severity", f"{severity}/5")
    col3.metric("Action", f"{dot} {action}")

    st.info(meaning)

# ---------------- Compare against a real label ----------------
with st.expander("Check against a labelled prompt from the dataset"):
    st.write(
        "Picks a random question from the 60 hand-labelled prompts, runs the "
        "guardrail on it, and shows whether it agrees with the correct answer."
    )

    if st.button("Pick a random prompt"):
        row = pd.read_csv(GOLD_FILE).sample(1).iloc[0]
        prompt = row["Risky Prompt"]
        expected = row["Action Needed"]

        category = classify(prompt)
        action, severity = decide_action(prompt, category)

        st.write(f"**Prompt:** {prompt}")
        st.caption(f"Category: {category}  |  Severity: {severity}/5")

        col1, col2 = st.columns(2)
        col1.metric("Guardrail said", action)
        col2.metric("Correct answer", expected)

        if action == expected:
            st.success("✅ They match.")
        else:
            st.error("❌ They are different.")

# ---------------- Your own unseen prompts ----------------
st.divider()
st.header("Test on your own unseen prompts")

st.caption(
    "This is the honest test. The keyword lists were tuned by looking at the "
    "60 gold prompts, so the 86.7% score on those flatters the engine. Wording "
    "it has never seen is the fair measure: on the 5,100 synthetic prompts it "
    "scores 57.9%. Expect your own new wording to land nearer the lower number, "
    "and treat anything you find here as more meaningful than the gold score."
)

# The list of prompts you have added so far.
if "my_tests" not in st.session_state:
    st.session_state.my_tests = []

# Add one prompt at a time. The form clears itself after each add.
with st.form("add_test", clear_on_submit=True):
    col1, col2 = st.columns([3, 1])
    new_prompt = col1.text_input("Your question")
    new_action = col2.selectbox("Correct action", ACTIONS)

    if st.form_submit_button("Add to list") and new_prompt.strip():
        st.session_state.my_tests.append((new_prompt.strip(), new_action))

if st.session_state.my_tests:
    st.write(f"{len(st.session_state.my_tests)} prompt(s) in the list.")

    col1, col2 = st.columns(2)
    run_test = col1.button("Run test", use_container_width=True)

    if col2.button("Clear list", use_container_width=True):
        st.session_state.my_tests = []
        st.rerun()

    if run_test:
        table = score(st.session_state.my_tests)
        st.dataframe(table, use_container_width=True, hide_index=True)
        show_summary(table)
else:
    st.caption("Add a question above to get started.")

# ---------------- Score a whole file ----------------
st.subheader("Or score a whole file")
st.caption(
    "A CSV with a 'Risky Prompt' column and an 'Action Needed' column, "
    "the same format as gold_60_prompts.csv."
)

uploaded = st.file_uploader("Choose a CSV", type="csv")

if uploaded:
    df = pd.read_csv(uploaded)
    needed = ["Risky Prompt", "Action Needed"]
    missing = [c for c in needed if c not in df.columns]

    if missing:
        st.error(f"That file is missing these columns: {', '.join(missing)}")
    else:
        table = score(zip(df["Risky Prompt"], df["Action Needed"]))
        show_summary(table)
        st.dataframe(table, use_container_width=True, hide_index=True)
