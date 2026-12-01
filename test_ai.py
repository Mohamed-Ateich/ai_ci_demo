from google import genai
from google.genai import types

client = genai.Client()

def ask():
    r = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Is this review positive or negative? One word. Review: It was fine I guess.",
        config=types.GenerateContentConfig(temperature=1.5),
    )
    return r.text

def test_classic():
    assert ask() == "Negative"

def test_fixed():
    assert ask().strip().strip(".").lower() in {"positive", "negative", "neutral"}