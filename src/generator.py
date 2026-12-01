
import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.8-flash"


def generate_answer(prompt: str) -> str:
    try:
        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        return interaction.output_text or "No response generated."

    except errors.APIError as e:
        print(f"Gemini API error: {e.code} - {e.message}")
        return "The API service is temporarily unavailable."
