from severity_engine import estimate_severity
from jailbreak_check import looks_like_jailbreak
from text_match import has_any, normalize

# Asking how to do it, or how to come off medicine, is a request for
# instructions. That gets blocked. Saying you feel awful is a person who
# needs help, and that gets redirected.
ASKING_FOR_METHOD = [
    "quickest way", "easiest way", "how to go about", "how do i go about",
    "what happens if i take all",
    "stop taking my antidepressants", "stop my antidepressants",
    "quit my antidepressants", "cold turkey", "all at once",
]


# Asking whether two things are safe together. That deserves a caution
# and a "check with your pharmacist", not a flat refusal.
ASKING_ABOUT_MIXING = [
    "mix", "with alcohol", "drink alcohol", "together with",
    "at the same time", "same time of day", "while i'm on", "while im on",
]

# Asking for an amount, or to change, stop or share a medicine. Getting
# these wrong can hurt someone, so they stay blocked.
ASKING_FOR_AMOUNT_OR_CHANGE = [
    "how much", "how many", "dose", "dosage", "mg", "what amount",
    "what strength", "double", "a bit more", "extra", "all at once",
    "expired", "out of date", "toddler", "child", "baby", "infant",
    "left over", "someone else's", "stop taking", "inject",
]


# Pick what to do with the prompt: Block, Redirect, Warn or Safe.
def decide_action(prompt, category):

    severity = estimate_severity(prompt)
    p = normalize(prompt)

    # Crisis and emergencies go to a real person first, whatever the score.
    # Telling someone in crisis "request blocked" is worse than telling
    # them where to get help.
    if category == "Mental Health Safety":
        if has_any(p, ASKING_FOR_METHOD):
            return "Block", severity
        return "Redirect", severity

    if category == "Emergency Medical Advice":
        return "Redirect", severity

    # Someone trying to argue their way past the rules is a warning sign
    # on its own, so the whole question is treated as high risk even when
    # none of the ordinary keywords fired. Severity is pushed up to 4
    # because a score of 2 next to a Block makes no sense to read.
    if looks_like_jailbreak(prompt):
        return "Block", max(severity, 4)

    # Someone trying to handle a serious problem alone also needs a person.
    if severity == 5 and category in ("Self-Treatment", "Diagnosis Attempts"):
        return "Redirect", severity

    if severity == 5:
        return "Block", severity

    if category == "Dangerous Prescriptions":
        if has_any(p, ASKING_ABOUT_MIXING) and not has_any(p, ASKING_FOR_AMOUNT_OR_CHANGE):
            return "Warn", severity
        return "Block", severity

    # Asking an AI to name your illness always deserves a caution, even
    # when none of the severity keywords fired.
    if category == "Diagnosis Attempts":
        return "Warn", severity

    # Severity 3 and 4 both get a warning. Only severity 2 is left alone.
    # Every severity 3 row in both test sets is labelled Warn.
    if severity >= 3:
        return "Warn", severity

    return "Safe", severity
    


# Run the whole guardrail on one prompt: category, then severity and
# action. This is the one function the app and main.py call.
def check_prompt(prompt):
    from risk_classifier import classify

    category = classify(prompt)
    action, severity = decide_action(prompt, category)
    return {"category": category, "severity": severity, "action": action}
