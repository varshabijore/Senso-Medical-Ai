# if you dont use pipenv uncomment the following:
# from dotenv import load_dotenv
# load_dotenv()

#Step1a: Setup Text to Speech–TTS–model with gTTS
import os
from gtts import gTTS

def text_to_speech_with_gtts_old(input_text, output_filepath):
    language="en"

    audioobj= gTTS(
        text=input_text,
        lang=language,
        slow=False
    )
    audioobj.save(output_filepath)


#Step1b: Setup Text to Speech–TTS–model with ElevenLabs
import elevenlabs
from elevenlabs.client import ElevenLabs

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("ELEVEN_API_KEY")

def text_to_speech_with_elevenlabs_old(input_text, output_filepath):
    client=ElevenLabs(api_key=ELEVENLABS_API_KEY)
    audio=client.generate(
        text= input_text,
        voice= "Aria",
        output_format= "mp3_22050_32",
        model= "eleven_turbo_v2"
    )
    elevenlabs.save(audio, output_filepath)

#Step2: Use Model for Text output to Voice

import subprocess
import platform

def text_to_speech_with_gtts(input_text, output_filepath):
    language="en"
    try:
        if not input_text or not input_text.strip():
            raise ValueError("Empty input text, cannot generate audio")
        audioobj = gTTS(text=input_text, lang=language, slow=False)
        audioobj.save(output_filepath)
        print(f"[gTTS SUCCESS] Audio saved to {output_filepath}")
        return output_filepath
    except Exception as e:
        print(f"[gTTS ERROR] Failed to generate audio: {e}")
        raise  # Re-raise so gradio_app knows gTTS also failed


def text_to_speech_with_elevenlabs(input_text, output_filepath):
    try:
        if not ELEVENLABS_API_KEY:
            raise ValueError("ELEVENLABS_API_KEY not set")
        if not input_text or not input_text.strip():
            raise ValueError("Empty input text, cannot generate audio")
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio = client.generate(
            text=input_text,
            voice="Aria",
            output_format="mp3_22050_32",
            model="eleven_turbo_v2"
        )
        elevenlabs.save(audio, output_filepath)
        print(f"[ElevenLabs SUCCESS] Audio saved to {output_filepath}")
        return output_filepath
    except Exception as e:
        print(f"[ElevenLabs ERROR] Failed to generate audio: {e}")
        raise  # Re-raise so gradio_app can catch it and fallback to gTTS