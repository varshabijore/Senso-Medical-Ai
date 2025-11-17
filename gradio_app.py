# if you dont use pipenv uncomment the following:
# from dotenv import load_dotenv
# load_dotenv()

#VoiceBot UI with Gradio
import os
import gradio as gr

from brain_of_the_doctor import encode_image, analyze_image_with_query
from voice_of_the_patient import record_audio, transcribe_with_groq
from voice_of_the_doctor import text_to_speech_with_gtts, text_to_speech_with_elevenlabs

#load_dotenv()

system_prompt="""You have to act as a professional doctor, i know you are not but this is for learning purpose. 
            What's in this image?. Do you find anything wrong with it medically? 
            If you make a differential, suggest some remedies for them. Donot add any numbers or special characters in 
            your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person.
            Donot say 'In the image I see' but say 'With what I see, I think you have ....'
            Dont respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, 
            Keep your answer concise (max 2 sentences). No preamble, start your answer right away please"""


def process_inputs(audio_filepath, image_filepath):
    # Determine whether to use live Groq APIs or local mock mode
    groq_api_key = os.environ.get("GROQ_API_KEY")
    env_use_mock = os.environ.get("USE_MOCK", "").lower() in ("1", "true", "yes")
    use_mock = env_use_mock or not bool(groq_api_key)

    # Mode label for UI (compute early for error returns)
    mode_label = "LIVE (GROQ configured)" if groq_api_key else "MOCK (no GROQ_API_KEY)"

    print(f"\n[DEBUG] Audio filepath from Gradio: {audio_filepath}")
    print(f"[DEBUG] Image filepath from Gradio: {image_filepath}")
    print(f"[DEBUG] Mode: {mode_label}")

    # If Gradio didn't provide an audio file (user didn't allow mic), try local recording
    if not audio_filepath:
        try:
            logging_msg = "No audio input from Gradio — falling back to local microphone recording."
            print(f"[INFO] {logging_msg}")
            audio_filepath = record_audio()
            print(f"[DEBUG] Successfully recorded audio to: {audio_filepath}")
        except Exception as e:
            err = f"[RECORDING_ERROR] Failed to record audio: {e}"
            print(f"[ERROR] {err}")
            return mode_label, err, "No image provided for me to analyze" if not image_filepath else "", None

    print(f"[DEBUG] Using audio file: {audio_filepath}")

    speech_to_text_output = transcribe_with_groq(stt_model="whisper-large-v3",
                                                 audio_filepath=audio_filepath,
                                                 groq_api_key=groq_api_key,
                                                 use_mock=use_mock)
    print(f"[DEBUG] STT Output: {speech_to_text_output[:100] if len(speech_to_text_output) > 100 else speech_to_text_output}")

    # Handle the image input
    if image_filepath:
        encoded = encode_image(image_filepath)
        doctor_response = analyze_image_with_query(query=system_prompt + " " + speech_to_text_output,
                                                   model="meta-llama/llama-4-scout-17b-16e-instruct",
                                                   encoded_image=encoded,
                                                   groq_api_key=groq_api_key,
                                                   use_mock=use_mock)
    else:
        doctor_response = "No image provided for me to analyze"

    # Generate voice response: try gTTS (free, reliable), then ElevenLabs (premium, optional)
    audio_file = "final.mp3"
    try:
        print("[VOICE] Attempting gTTS...")
        text_to_speech_with_gtts(input_text=doctor_response, output_filepath=audio_file)
        print("[VOICE] ✓ Using gTTS (free text-to-speech)")
    except Exception as e:
        print(f"[VOICE] gTTS failed: {e}")
        try:
            print("[VOICE] Attempting ElevenLabs fallback...")
            text_to_speech_with_elevenlabs(input_text=doctor_response, output_filepath=audio_file)
            print("[VOICE] ✓ Using ElevenLabs (premium voice)")
        except Exception as e2:
            print(f"[VOICE] Both TTS methods failed. Error: {e2}")
            # Create a silent placeholder so UI doesn't break
            audio_file = None

    return mode_label, speech_to_text_output, doctor_response, audio_file


# Create the interface
iface = gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone"], type="filepath"),
        gr.Image(type="filepath")
    ],
    outputs=[
        gr.Textbox(label="Mode", lines=1),
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor's Response"),
        gr.Audio(type="filepath")
    ],
    title="Senso Medical AI "
)

iface.launch(debug=True)
'''from pydub import AudioSegment
import numpy as np

def play_audio():
    audio = AudioSegment.from_mp3("final.mp3")
    samples = np.array(audio.get_array_of_samples())
    return audio.frame_rate, samples  # Gradio samajh jayega ise audio samajhna

gr.Interface(
    fn=play_audioTemp.mp3",
    inputs=None,
    outputs=gr.Audio()
).launch()'''

#http://127.0.0.1:7860
#http://127.0.0.1:7861