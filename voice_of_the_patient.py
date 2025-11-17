# if you dont use pipenv uncomment the following:
# from dotenv import load_dotenv
# load_dotenv()

#Step1: Setup Audio recorder (ffmpeg & portaudio)
# ffmpeg, portaudio, pyaudio
import logging
import speech_recognition as sr
import wave

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def record_audio(file_path=None, timeout=20, phrase_time_limit=None, fallback_duration=5):
    """Record audio and save to a WAV file.

    Tries three approaches, in order:
    1. Use `speech_recognition.Microphone()` (PyAudio/PortAudio) to capture a phrase.
    2. If that fails, fall back to `sounddevice` to record a fixed-duration clip.

    Returns the path to the saved WAV file. Raises an Exception on fatal failures.
    """
    recognizer = sr.Recognizer()

    if not file_path:
        file_path = "recorded_input.wav"

    # Attempt sounddevice first (non-blocking fixed-duration capture)
    try:
        import sounddevice as sd
        import numpy as np
        import wave

        duration = phrase_time_limit or fallback_duration
        samplerate = 16000
        channels = 1

        logging.info(f"Recording with sounddevice for {duration} seconds...")
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=channels, dtype='int16')
        sd.wait()
        data = recording.reshape(-1)

        if not file_path.lower().endswith('.wav'):
            file_path = file_path + '.wav'

        with wave.open(file_path, 'wb') as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(samplerate)
            wf.writeframes(data.tobytes())

        logging.info(f"Audio saved to {file_path} (sounddevice)")
        return file_path
    except Exception as e:
        logging.warning(f"sounddevice recording failed or not available: {e}")

    # Fallback: speech_recognition Microphone (phrase-based)
    try:
        with sr.Microphone() as source:
            logging.info("Adjusting for ambient noise (speech_recognition)...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info("Start speaking now (speech_recognition)...")

            audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            logging.info("Recording complete (speech_recognition).")

            wav_bytes = audio_data.get_wav_data()
            if not file_path.lower().endswith('.wav'):
                file_path = file_path + '.wav'
            with open(file_path, 'wb') as f:
                f.write(wav_bytes)

            logging.info(f"Audio saved to {file_path} (speech_recognition)")
            return file_path
    except Exception as e:
        logging.warning(f"speech_recognition Microphone recording failed: {e}")

    err = "No available audio recording method succeeded. Ensure a microphone is connected and either sounddevice or PyAudio is installed."
    logging.error(err)
    raise RuntimeError(err)

# Step2: Setup Speech to text–STT–model for transcription
import os
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
stt_model = "whisper-large-v3"


def transcribe_with_groq(*, stt_model="whisper-large-v3", audio_filepath=None, GROQ_API_KEY=None, groq_api_key=None, use_mock=False):
    """Transcribe audio using Groq.

    Accepts either `GROQ_API_KEY` or `groq_api_key` as a keyword for compatibility.
    If `use_mock=True` or the API key is not set, returns a mock transcription.
    The function safely handles missing audio files without raising exceptions.
    """
    api_key = GROQ_API_KEY or groq_api_key or GROQ_API_KEY or os.environ.get("GROQ_API_KEY")

    # If explicit mock requested, return mock
    if use_mock or not api_key:
        logging.info("Using mock transcription (no GROQ API key or use_mock=True).")
        return "[MOCK TRANSCRIPTION] This is a mock transcription (no GROQ_API_KEY)."

    if not audio_filepath:
        logging.error("No audio_filepath provided to transcribe_with_groq.")
        return "[TRANSCRIPTION_ERROR] No audio_filepath provided."

    if not os.path.exists(audio_filepath):
        logging.error(f"Audio file not found: {audio_filepath}")
        return f"[TRANSCRIPTION_ERROR] Audio file not found: {audio_filepath}"

    try:
        client = Groq(api_key=api_key)
        with open(audio_filepath, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model=stt_model,
                file=audio_file,
                language="en"
            )
        return transcription.text
    except Exception as e:
        logging.error(f"Transcription failed: {e}")
        return f"[TRANSCRIPTION_ERROR] {e}"
