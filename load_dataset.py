"""Loads the gold test set."""

import pandas as pd

# The small hand-written test set. Kept as-is and never generated.
DATASET_PATH = "gold_60_prompts.csv"

# Read the gold prompts into a table.
def load_dataset():

    df = pd.read_csv(DATASET_PATH)
    return df
