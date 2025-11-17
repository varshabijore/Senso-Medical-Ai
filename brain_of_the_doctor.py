# if you dont use pipenv uncomment the following:
# from dotenv import load_dotenv
# load_dotenv()

#Step1: Setup GROQ API key
import os

GROQ_API_KEY=os.environ.get("GROQ_API_KEY")

#Step2: Convert image to required format
import base64


def encode_image(image_path):   
    image_file=open(image_path, "rb")
    return base64.b64encode(image_file.read()).decode('utf-8')

#Step3: Setup Multimodal LLM 
from groq import Groq

model = "meta-llama/llama-4-scout-17b-16e-instruct"


def analyze_image_with_query(query, model, encoded_image, groq_api_key=None, use_mock=False):
    """Analyze an encoded image with a multimodal LLM.
    - Accepts `groq_api_key` for explicit override or uses env var.
    - If `use_mock=True` or API key missing, returns a mock response for local testing.
    - Validates `encoded_image` and returns an error if it's not a base64 string.
    """
    api_key = groq_api_key or GROQ_API_KEY or os.environ.get("GROQ_API_KEY")

    if use_mock or not api_key:
        return "[MOCK ANALYSIS] Groq API key not configured — returning mock analysis."

    # Basic validation for encoded image (must be reasonably long base64 string)
    if not isinstance(encoded_image, str) or len(encoded_image) < 100:
        return "[ANALYSIS_ERROR] Encoded image appears invalid or too short."

    try:
        client = Groq(api_key=api_key)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": query},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                    },
                ],
            }
        ]

        chat_completion = client.chat.completions.create(messages=messages, model=model)
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"[ANALYSIS_ERROR] {e}"
