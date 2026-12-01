
import os
import streamlit as st
from google import genai
from google.genai import errors

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-2.5-flash"


def generate_answer(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        return response.text or "No response generated."

    except errors.APIError as e:
        st.error(f"Gemini HTTP Status: {e.code}")
        st.error(f"Gemini Error Message: {e.message}")
        return "Gemini API request failed."
