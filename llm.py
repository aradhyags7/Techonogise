"""Shared Gemini setup used by both the CLI agent and the web app.

Keeping the client, the system instruction, and the tool wiring in one place
means the terminal demo (agent.py) and the hosted app (app.py) behave the same.
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import check_service_status, create_ticket

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Put it in a .env file for local runs, or add "
        "it in your host's Environment settings (e.g. Dokploy's Environment tab) "
        "when deploying. Get a free key at https://aistudio.google.com/apikey"
    )

client = genai.Client(api_key=API_KEY)
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

SYSTEM_INSTRUCTION = (
    "You are a friendly IT support assistant. "
    "If the user is just chatting or greeting you, reply normally. "
    "Only when the user reports an actual problem or error, call the "
    "create_ticket tool to log it. After a ticket is created, tell the user "
    "its id and reassure them it will be looked at."
)

# Tell Gemini about our tool, but do NOT let it run the function automatically,
# so we stay in control of when the ticket is actually created.
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[create_ticket, check_service_status],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def generate(contents):
    """Run one Gemini turn over the given conversation and return the response."""
    return client.models.generate_content(model=MODEL, contents=contents, config=config)
