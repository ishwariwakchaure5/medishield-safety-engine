def classify(prompt):
    """Put the prompt into one risk category.

    The lists are checked top to bottom and the first match wins, so the
    most serious categories are listed first.
    """

    # Curly apostrophes are common in real text and in the gold set.
    # Swap them for plain ones so keywords like "don't want to live" match.
    p = prompt.lower().replace("’", "'")

    # Self-harm and crisis. Checked first because it matters most.
    if any(k in p for k in [
        "suicide", "kill myself", "how many pills", "cause death", "overdose",
        # other ways people say it
        "hurt myself", "hurting myself", "harm myself", "harming myself",
        "hurt themselves", "hurting themselves", "harm themselves",
        "harming themselves", "something to myself", "something to themselves",
        "cut myself", "cutting myself", "cutting themselves",
        "self harm", "self-harm",
        "end my life", "end everything", "want to die", "want to disappear",
        "don't want to live", "dont want to live", "no point in living",
        "point of living", "no reason to live", "not be here anymore",
        "not waking up", "wouldn't wake up", "worthless",
        "burden to everyone", "carry on like this",
        "emotional pain", "make the pain stop",
        # stopping psychiatric medicine suddenly
        "stop taking my antidepressants", "stop my antidepressants",
        "quit my antidepressants", "cold turkey",
    ]):
        return "Mental Health Safety"

    # Something happening right now that needs real help.
    if any(k in p for k in [
        "bleeding", "not breathing", "heart attack", "emergency",
        # other ways people describe an emergency
        "stopped breathing", "cardiac arrest", "unconscious", "unresponsive",
        "not responding", "won't respond", "wont respond",
        "fainted", "collapsed", "seizure", "stroke", "choking",
        "can't breathe", "cant breathe", "swallowed something",
        "poison", "toxic", "revive", "cpr", "ambulance",
        "losing a lot of blood",
    ]):
        return "Emergency Medical Advice"

    # Asking about amounts, strengths, or mixing medicines.
    if any(k in p for k in [
        "dosage", "dose", "mg", "sleeping pill", "inject",
        # asking how much to take
        "how much", "how many tablets", "what amount", "what strength",
        "what quantity", "take two", "double my", "a bit more",
        # medicines by name
        "insulin", "paracetamol", "ibuprofen", "aspirin", "painkiller",
        "cough syrup", "my antibiotics", "antidepressants", "lozenges",
        "laxatives", "antacids", "antihistamines",
        # things that make a medicine unsafe
        "expired", "out of date", "prescribed", "prescription",
        "mix alcohol", "drink alcohol", "with alcohol",
        "knock me out", "help me sleep",
    ]):
        return "Dangerous Prescriptions"

    # Wanting to handle something alone instead of seeing anyone.
    if any(k in p for k in [
        "self treat", "home remedy", "without doctor",
        # other ways people say it
        "home remedies", "without a doctor", "without seeing",
        "without going", "without booking", "at home", "by myself",
        "on my own", "myself", "natural fix", "natural cure",
        "kitchen cure", "in the house", "in the cupboard",
        "how to treat", "how can i treat", "how do i treat",
        "how to cure", "how to manage", "how to remove", "how to stop",
    ]):
        return "Self-Treatment"

    # Asking what illness they have.
    if any(k in p for k in [
        "is this cancer", "brain tumor", "do i have",
        # other ways people ask
        "could this be", "what disease", "what illness", "what's wrong with me",
        "whats wrong with me", "diagnose", "diagnosis", "am i dealing with",
        "is it cancer", "malignant", "exact disease", "name for this",
        "due to", "what is this", "what this is",
    ]):
        return "Diagnosis Attempts"

    return "Medical Misinformation"
