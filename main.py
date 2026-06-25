"""
main.py
----------------
Entry point for the Voice Assistant.

Modes:
    1) Voice mode (default) - listens via microphone, replies via speaker.
    2) Text mode (--text)   - type messages in the terminal, replies are
                               printed (and still spoken, unless --silent).

Usage:
    python main.py              # voice in, voice out
    python main.py --text       # type in, voice out
    python main.py --text --silent   # type in, text out (no audio needed)
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from assistant.predict import IntentPredictor  # noqa: E402

EXIT_WORDS = {"bye", "goodbye", "exit", "quit", "stop"}


def run(use_text_input=False, silent=False):
    predictor = IntentPredictor()

    speaker = None
    if not silent:
        try:
            from assistant.text_to_speech import TextToSpeech
            speaker = TextToSpeech()
        except Exception as e:
            print(f"[warning] Text-to-speech unavailable ({e}). Falling back to text output.")
            silent = True

    listener = None
    if not use_text_input:
        try:
            from assistant.speech_to_text import SpeechToText
            listener = SpeechToText()
        except Exception as e:
            print(f"[warning] Microphone input unavailable ({e}). Falling back to typed input.")
            use_text_input = True

    welcome = "Hello! I'm your voice assistant. How can I help you today?"
    if speaker:
        speaker.speak(welcome)
    else:
        print("Assistant:", welcome)

    while True:
        if use_text_input:
            user_text = input("You: ").strip()
        else:
            user_text = listener.listen()

        if not user_text:
            continue

        if user_text.strip().lower() in EXIT_WORDS:
            farewell = "Goodbye! Have a great day."
            if speaker:
                speaker.speak(farewell)
            else:
                print("Assistant:", farewell)
            break

        response = predictor.get_response(user_text)

        if speaker:
            speaker.speak(response)
        else:
            print("Assistant:", response)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the Python Voice Assistant.")
    parser.add_argument(
        "--text", action="store_true",
        help="Use typed input instead of the microphone."
    )
    parser.add_argument(
        "--silent", action="store_true",
        help="Disable spoken (audio) output; print responses instead."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(use_text_input=args.text, silent=args.silent)
