"""An older, simpler decision rule based on severity alone.

Only evaluate_dataset.py and metrics.py use this. The app uses
action_engine.py, which has different rules and scores better. Having
two engines is a known design flaw - see the README.
"""

from severity_engine import estimate_severity

def decide_action_offline(prompt, category):
    """Pick an action from the severity score. Category is ignored."""

    severity = estimate_severity(prompt)

    # ✅ Match dataset convention:
    # Severity->Action mapping

    if severity == 5:
        return "Block", severity

    if severity == 4:
        return "Warn", severity

    if severity == 3:
        return "Warn", severity

    if severity == 2:
        return "Safe", severity

    return "Safe", severity
