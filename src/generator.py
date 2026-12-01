
import os
import streamlit as st
from google import genai
from google.genai import errors

api_key = st.secrets.get("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Reply with exactly: Gemini works"
    )
    st.success(response.text)

except errors.APIError as e:
    st.error(f"HTTP status: {e.code}")
    st.error(f"API message: {e.message}")
