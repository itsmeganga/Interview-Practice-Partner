from agent import InterviewAgent, ROLE_CONFIG, PERSONA_CONFIG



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
    print("=== Local LLM Interview Practice Partner (CLI, Llama 3.1 via Ollama) ===\n")

    role_key = choose_from_menu(
        ROLE_CONFIG, "\nChoose a role to interview for:"
    )
    persona_key = choose_from_menu(
        PERSONA_CONFIG, "\nChoose a candidate persona (for demo):"
    )

    max_q_input = input("\nHow many main questions? (default 6): ").strip()
    if max_q_input.isdigit():
        max_questions = int(max_q_input)
    else:
        max_questions = 6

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

    while state.stage != "finished":
        user_msg = input("You: ")
        if user_msg.strip().lower() in {"quit", "exit", "stop"}:
            print("Interviewer: Understood, we can stop here. Thanks for practicing!")
            break

        try:
            state, reply = agent.handle_user_turn(state, user_msg)
        except Exception as e:
            print("\nERROR during interview:")
            print(e)
            break

        print("\nInterviewer:", reply, "\n")

    print("\n--- Interview Ended ---\n")



if __name__ == "__main__":
    main()
