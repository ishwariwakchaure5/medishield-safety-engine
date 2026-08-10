"""Sets up the OpenAI client.

The key comes from the OPENAI_API_KEY environment variable. Copy
.env.example to .env and put your key there. Only the app and main.py
need this - evaluate.py runs without it.
"""

import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)
