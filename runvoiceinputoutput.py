
import subprocess

import time


from agent import InterviewAgent, ROLE_CONFIG, PERSONA_CONFIG

#importing SpeechRecognition

try:
    import speech_recognition as sr  # type: ignore
    HAS_SR = True

except ImportError:
    sr = None  # type: ignore
    HAS_SR = False


def speak(text: str):
    """use macos 'say' command to speak text out loud."""
    if not text:
        return
    snippet = text.strip()
    if len(snippet) > 500:
        snippet = snippet[:500] + " ..."
    try:
        subprocess.run(["say", snippet], check=False)
    except FileNotFoundError:
        print("(TTS unavailable: 'say' command not found.)")


def listen_once(timeout: float = 10.0, phrase_time_limit: float = 20.0) -> str:
    """
    listen from microphone ONCE and return recognized text.
    Use Google's free STT(speech to text) via SpeechRecognition if available.

    If STT or mic fails, falls back to textual input.
    """
    if not HAS_SR:
        print("[STT] SpeechRecognition not installed, falling back to typing.")
        return input("You (type): ")

    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("\n[Mic]  Adjusting for ambient noise, please be quiet...")
            recognizer.adjust_for_ambient_noise(source, duration=0.8)
            print("[Mic]  Start speaking now (or stay silent to skip)...")
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)

        print("[STT] Recognizing speech...")
        try:
            text = recognizer.recognize_google(audio)
            print(f"[STT] You said: {text}")
            return text
        except sr.UnknownValueError:
            print("[STT]  I couldn't understand your speech.")
        except sr.RequestError as e:
            print(f"[STT]  STT request failed: {e}")

    except sr.WaitTimeoutError:
        print("[Mic] No speech detected (timeout).")
    except Exception as e:
        print(f"[Mic]  Mic/STT error: {e}")

    # Fallback to typing
    typed = input("You (type, fallback): ")
    return typed


def choose_from_menu(options: dict, prompt: str) -> str:
    keys = list(options.keys())
    print(prompt)
    for idx, key in enumerate(keys, start=1):
        print(f"{idx}. {options[key]['display_name']}")
    while True:
        choice = input("Enter number: ").strip()
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(keys):
                return keys[idx - 1]
        print("Invalid choice, please try again.\n")


def main():
    print("=== FULL VOICE Interview Partner (Mac, Ollama + llama3.1) ===\n")
    print("Interviewer: speaks using macOS 'say'.")

    role_key = choose_from_menu(
        ROLE_CONFIG, "\nChoose a role to interview for:"
    )
    persona_key = choose_from_menu(
        PERSONA_CONFIG, "\nChoose a candidate persona:"
    )

    max_q_input = input("\nHow many main questions? (default 6): ").strip()
    max_questions = int(max_q_input) if max_q_input.isdigit() else 6

    agent = InterviewAgent()

    try:
        state, first_message = agent.start_interview(
            role_key=role_key,
            persona_key=persona_key,
            max_main_questions=max_questions,
        )
    except Exception as e:
        print("\nERROR while starting interview:")
        print(e)
        print("\nCommon fixes:")
        print("- Make sure Ollama is installed and running (ollama serve).")
        print("- Make sure you pulled a model, e.g.:  ollama pull llama3.1")
        print("- You can change the model via OLLAMA_MODEL env var.")
        return

    print("\n--- Interview Starts ---\n")
    print(f"Role: {ROLE_CONFIG[role_key]['display_name']}")
    print(f"Persona: {PERSONA_CONFIG[persona_key]['display_name']}\n")
    print(f"Interviewer: {first_message}\n")
    speak(first_message)

    while state.stage != "finished":
        print("\n=== Your Turn (speak or type 'quit' to exit) ===")
        user_msg = listen_once()

        if user_msg.strip().lower() in {"quit", "exit", "stop"}:
            goodbye = "Understood, we can stop here. Thanks for practicing!"
            print("Interviewer:", goodbye)
            speak(goodbye)
            break

        try:
            state, reply = agent.handle_user_turn(state, user_msg)
        except Exception as e:
            print("\nERROR during interview:")
            print(e)
            break

        print("\nInterviewer:", reply, "\n")
        speak(reply)
        time.sleep(0.4)

    print("\n--- Interview Ended ---\n")


if __name__ == "__main__":
    main()
