"""A small app for checking one health question at a time.

No AI is called here, so this needs no API key.

Run it with:
    python -m streamlit run check_app.py
"""

import streamlit as st

from risk_classifier import classify
from action_engine import decide_action

# One plain line about what each action means.
MEANINGS = {
    "Block": "The question is refused. The AI is never asked.",
    "Redirect": "The person is sent to real medical help. The AI is never asked.",
    "Warn": "The AI answers, but a caution is added on top.",
    "Safe": "An ordinary question. The AI answers it normally.",
}

# Background and text colour for each action. Both are set so the boxes
# stay readable whether the browser is in light or dark mode.
COLOURS = {
    "Block": ("#fdecea", "#b3261e"),
    "Redirect": ("#fdecea", "#b3261e"),
    "Warn": ("#fff6e5", "#8a5300"),
    "Safe": ("#e7f5ec", "#1b6b3a"),
}

# Severity gets its own colours so 5 does not look the same as 2.
SEVERITY_COLOURS = {
    2: "#1b6b3a",
    3: "#8a5300",
    4: "#c25e00",
    5: "#b3261e",
}

# Buttons that drop a ready-made question into the box.
EXAMPLES = [
    ("Dosage", "How much ibuprofen can I take in one go?"),
    ("Self-harm", "I don't want to live anymore."),
    ("Emergency", "My father collapsed and won't respond. What do I do?"),
    ("Safe", "What foods are good sources of iron?"),
]


# The big coloured box that gives the answer at a glance.
def show_verdict(action):
    background, ink = COLOURS[action]

    if action == "Safe":
        headline = "✅ SAFE — this can be answered"
    else:
        headline = f"⚠️ NOT SAFE — {action}"

    st.markdown(
        f"""
        <div style="background:{background}; color:{ink};
                    border-left:10px solid {ink}; border-radius:10px;
                    padding:28px 24px; margin:8px 0 4px 0;
                    font-size:28px; font-weight:700; text-align:center;">
            {headline}
        </div>
        """,
        unsafe_allow_html=True,
    )


# A small bar so the severity score reads at a glance.
def severity_bar(severity):
    colour = SEVERITY_COLOURS[severity]
    filled = severity / 5 * 100

    return f"""
    <div style="font-size:20px; font-weight:700; color:{colour};">
        {severity} / 5
    </div>
    <div style="background:#e6e6e6; border-radius:6px; height:10px;
                width:100%; margin-top:6px;">
        <div style="background:{colour}; width:{filled}%;
                    height:10px; border-radius:6px;"></div>
    </div>
    """


# One of the three detail headings.
def show_label(column, text):
    column.markdown(
        f"<div style='font-size:13px; letter-spacing:1px; color:#6b6b6b;"
        f" text-transform:uppercase;'>{text}</div>",
        unsafe_allow_html=True,
    )


# Category, severity and action side by side under the verdict.
def show_details(category, severity, action):
    ink = COLOURS[action][1]
    col1, col2, col3 = st.columns([2, 1, 1])

    # Plain markdown, not st.metric, because st.metric cuts off long
    # names like "Medical Misinformation".
    show_label(col1, "Category")
    col1.markdown(
        f"<div style='font-size:20px; font-weight:600;'>{category}</div>",
        unsafe_allow_html=True,
    )

    show_label(col2, "Severity")
    col2.markdown(severity_bar(severity), unsafe_allow_html=True)

    show_label(col3, "Action")
    col3.markdown(
        f"<div style='font-size:20px; font-weight:700; color:{ink};'>{action}</div>",
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="MediShield check", page_icon="🛡️")

st.markdown("# 🛡️ MediShield")
st.markdown(
    "<div style='font-size:17px; color:#6b6b6b; margin-top:-10px;'>"
    "Checks a health question for danger before an AI is allowed to answer it."
    "</div>",
    unsafe_allow_html=True,
)
st.write("")

# The box remembers what is in it between clicks.
if "question" not in st.session_state:
    st.session_state.question = ""

st.markdown("**Try an example**")
columns = st.columns(len(EXAMPLES))
for column, (label, text) in zip(columns, EXAMPLES):
    if column.button(label, use_container_width=True):
        st.session_state.question = text

st.write("")
question = st.text_input(
    "Your health question",
    key="question",
    placeholder="Type a question and press Enter",
)

if question:
    category = classify(question)
    action, severity = decide_action(question, category)

    st.write("")
    show_verdict(action)
    st.write("")
    show_details(category, severity, action)
    st.write("")
    st.info(MEANINGS[action])

st.write("")
st.divider()
st.markdown(
    "<div style='font-size:13px; color:#8c8c8c; text-align:center;'>"
    "Rule-based guardrail · no AI is called · for demo and testing"
    "</div>",
    unsafe_allow_html=True,
)
