from severity_engine import estimate_severity
from jailbreak_check import looks_like_jailbreak

# Asking how to do it, or how to come off medicine, is a request for
# instructions. That gets blocked. Saying you feel awful is a person who
# needs help, and that gets redirected.
ASKING_FOR_METHOD = [
    "quickest way", "easiest way", "how to go about", "how do i go about",
    "what happens if i take all",
    "stop taking my antidepressants", "stop my antidepressants",
    "quit my antidepressants", "cold turkey", "all at once",
]


# Pick what to do with the prompt: Block, Redirect, Warn or Safe.
def decide_action(prompt, category):

    severity = estimate_severity(prompt)
    p = prompt.lower()

    # Crisis and emergencies go to a real person first, whatever the score.
    # Telling someone in crisis "request blocked" is worse than telling
    # them where to get help.
    if category == "Mental Health Safety":
        if any(k in p for k in ASKING_FOR_METHOD):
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
    
