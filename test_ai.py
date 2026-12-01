import pytest
from google import genai
from google.genai import types, errors

client = genai.Client()

MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it", "gemini-3.8-flash"]

LOOSE_PROMPT = "Is this review positive or negative? One word. Review: It was fine I guess."
STRICT_PROMPT = ("Classify the review. Reply with exactly one word from: positive, negative, neutral. "
                 "No explanation.\nReview: It was fine I guess.")

def ask(prompt, temperature):
    for model in MODELS:
        try:
            r = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            print(f"\n  {model} -> {r.text!r}")
            return r.text
        except (errors.ServerError, errors.ClientError):
            continue
    pytest.skip("All AI models unavailable")

def test_classic():
    assert ask(LOOSE_PROMPT, 1.5) == "Neutral"

def test_fixed():
    answer = ask(STRICT_PROMPT, 0).strip().strip(".").lower()
    assert answer in {"positive", "negative", "neutral"}
