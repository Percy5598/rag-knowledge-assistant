
import os
import time
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

logging.basicConfig(level=logging.INFO)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.8-flash"

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=API_KEY)


def generate_answer(prompt: str) -> str:

    for attempt in range(3):
        try:
            response = client.interactions.create(
                model=MODEL_NAME,
                input=prompt
            )

            return response.output_text or "No response generated."

        except errors.APIError as e:
            logging.error(f"Gemini API error: {e.code} - {e.message}")

            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            return "The AI service is temporarily unavailable."

    return "Unable to generate an answer. Please try again."
