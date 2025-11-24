# AI Interview Practice Partner (Local LLM + Voice)

This project is a small interview practice agent that runs fully on a laptop using a local LLM (through Ollama).  
It can:

- Run a text-only interview in the terminal
- Read questions out loud (TTS)
- Optionally listen to your answers with the microphone (STT) and reply back, like a real conversation
- Remember earlier answers and ask follow-up questions
- Give a final feedback report at the end (scores + tips), without calling any cloud API

The goal is to be simple to run, easy to demo, and still show agent-like behaviour and design decisions clearly.


## 1. Project layout

Files in the main folder:

- `agent.py`  
  Core interview agent and state machine. Contains:
  - `InterviewAgent`
  - `InterviewState`
  - `AnswerEvaluation`
  - role and persona configs

- `llm_backends.py`  
  Thin wrapper around the local LLM (Ollama HTTP API). Handles:
  - model name
  - request payloads
  - timeouts
  - basic error handling

- `run_cli.py`  
  Simple text-only terminal interface.

- `runvoiceoutput.py`  
  Voice output version.  
  The interviewer speaks questions using text-to-speech, you type answers.

- `runvoiceinputoutput.py`  
  Full voice in + voice out version.  
  The interviewer speaks questions, you answer with your voice, it uses speech recognition to convert your voice to text, then continues.

- `requirements.txt`  
  Python dependencies.



---

## 2. What the agent can do (features)

### 2.1 Role-based interviews

Built-in roles:

- Software Engineer
- Sales Representative
- Retail Associate

Each role has its own description and a list of “competencies”, for example:

- **Software Engineer**:
  - `technical_knowledge`
  - `problem_solving`
  - `communication`
  - `collaboration`

### 2.2 Personas (for demo)

The interviewer adapts a bit depending on the “candidate persona” you choose:

- Confused User
- Efficient User
- Chatty User
- Edge Case User

These are not strict, but they change the tone and style to represent behaviour according to the user type.

### 2.3 Memory and follow-up

- The agent keeps a `conversation_history` list.
- It stores all assistant and user messages there.
- It also stores per-question evaluations (`AnswerEvaluation` objects) with scores and strengths/weaknesses.
- When deciding the next question, it looks at the weaker competencies so far and tries to ask a question that explores them more.
- For each answer, the LLM can suggest a `follow_up_question`.  
  If it does, and follow-up limit has not yet been reached, the agent asks that follow-up before moving on.

### 2.4 Final feedback report

At the end of the interview:

- The code does **not** call the LLM again.
- It uses only the stored scores and evaluations in Python.
- It calculates:
  - overall average score
  - average score per competency
  - strongest and weakest competency
- It prints a markdown-style feedback report with:
  - overall summary
  - per-competency analysis
  - simple practice tips

Because this logic is local, report is always generated, even if the LLM is slow or offline at the end.

---

## 3. Requirements

### 3.1 System

- macOS (tested on Apple Silicon MacBook Pro)
- Ollama installed and running
- Python 3.11+ (recommended to use a virtual environment)

### 3.2 Local LLM

The agent talks to a local model through Ollama.

1. Install Ollama from the official website.
2. Pull a model (for example):

   ```bash
   ollama pull llama3.1
   ```

3. Make sure Ollama is serving:  
   On macOS it usually runs as a background service.  
   To check:

   ```bash
   curl http://localhost:11434/api/tags
   ```

   JSON response listing `llama3.1` should appear along with any other models you pulled.

By default, the code expects:

- `host`: `http://localhost:11434`
- `model name`: `llama3.1`


### 3.3 Python setup

From the project folder (where `agent.py` lives):

#### 3.3.1 Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3.3.2 Install dependencies

```bash
pip install -r requirements.txt
```

This installs things like:

- `requests` or `httpx` (depending on how `llm_backends.py` is written)
- `pydantic`
- `python-dotenv` (if used)
- any TTS / STT packages listed

---

## 4. Running the different modes

### 4.1 Text-only CLI

Run:

```bash
source venv/bin/activate
python run_cli.py
```

**Flow:**

- It asks the user to select:
  - role
  - persona
  - number of main questions
- Then it starts the interview in the terminal.
- You type answers, it replies with questions and follow-ups.
- At the end, the final feedback report can be seen.

This mode is simple and good for showing the agent logic.

### 4.2 Voice output only

File: `runvoiceoutput.py`

Run:

```bash
source venv/bin/activate
python runvoiceoutput.py
```

**Behaviour:**

- Same as the CLI in terms of questions and logic.
- But the interviewer also speaks the questions using text-to-speech.
- Answers must be typed into the terminal.


### 4.3 Voice input + voice output (full voice)

File: `runvoiceinputoutput.py`

This mode will:

- Speak questions using TTS
- Listen on the microphone
- Use speech recognition to turn the input voice into text
- Feed that text to the agent
- Continue the interview

To run:

```bash
source venv/bin/activate
python runvoiceinputoutput.py
```

This script usually needs extra packages such as:

- `SpeechRecognition`
- `pyaudio` or an alternative (for microphone)
- a TTS library (for playback)

If any errors like the following is seen:

- `ModuleNotFoundError: No module named 'speech_recognition'`
- `Could not find PyAudio`

then install the missing packages while the virtual environment remains active, for example:

```bash
pip install SpeechRecognition
```

For PyAudio on macOS, PortAudio library is required first:

```bash
brew install portaudio
pip install pyaudio
```

Otherwise the following can still be used:

- text-only CLI mode (`run_cli.py`), or
- voice output only mode (`runvoiceoutput.py`), since those do not require mic input.

---

## 5. How the agent is designed (architecture)

This section explains the structure of the code.

### 5.1 Core data structures

In `agent.py`:

#### `InterviewState`

Holds the state of the current interview:

- `role_key` and `persona_key`
- `stage` (`intro`, `questioning`, `finished`)
- number of main questions asked
- maximum main questions
- last question asked
- flags for follow-up logic
- list of `AnswerEvaluation` objects
- `conversation_history` (list of `{role, content}` messages)

#### `AnswerEvaluation`

Keeps everything about one answer:

- the question text
- the raw answer text
- `score_overall` (1–5)
- `scores_by_competency` (dict like `{"technical_knowledge": 3, ...}`)
- `strengths` (list of strings)
- `weaknesses` (list of strings)
- `follow_up_question` (optional string)

There are also two config dictionaries:

- `ROLE_CONFIG`  
  For each role:
  - display name
  - plain English description
  - list of competencies with human-readable descriptions

- `PERSONA_CONFIG`  
  For each persona:
  - display name
  - description
  - a style hint used in the system prompt

There are also fallback question lists like `DEFAULT_FIRST_QUESTION` and `DEFAULT_MAIN_QUESTIONS` so the interview can still run even if the local LLM fails at some point.

### 5.2 LLM wrapper

In `llm_backends.py` there is a small `OllamaClient` class and an `LLMBackendError`:

- It builds HTTP requests for the Ollama REST API
- Sends prompt + messages to the chosen model
- Sets a reasonable timeout
- Raises a clear Python exception if:
  - Ollama is not running
  - the model is missing
  - the request times out

`agent.py` uses `self.llm.chat(...)` & does not know how HTTP works.

### 5.3 `InterviewAgent` behaviour

Main methods in `InterviewAgent`:

#### `start_interview(role_key, persona_key, max_main_questions)`

- Validates the role and persona.
- Builds an `InterviewState`.
- Asks the LLM to:
  - introduce the interview briefly
  - ask the first question
- On success, it stores the intro and first question in `conversation_history`.
- On failure, it uses a simple hard-coded intro and a default first question.
- Returns `(state, first_message)`.

#### `handle_user_turn(state, user_message)`

This is the main loop step:

1. Append the user message to `conversation_history`.
2. Call `_evaluate_answer(...)` to get scores and maybe a follow-up question.
3. Decide what to do next:
   - If there is a follow-up question and system has not hit the follow-up limit:
     - ask follow-up
   - Else if we still have main questions left:
     - call `_generate_next_question(...)`
     - ask the next main question
   - Else:
     - set `stage = "finished"`
     - call `_generate_final_feedback(...)`
     - return the final feedback report

### 5.4 How next questions are chosen

`_generate_next_question(state)` works like this:

- Builds a system prompt based on:
  - role
  - persona
  - competencies
- Summarises all previous evaluations in text form, including scores, strengths and weaknesses.
- Computes which competencies are weakest so far:
  - It averages scores per competency.
  - Sorts them from lowest to highest.
- Passes this list into the prompt so the LLM knows what to focus on.
- Adds the full `conversation_history` and this summary into the messages.
- Asks the LLM to produce **exactly one next question**, trying to:
  - not repeat topics too much
  - explore weaker areas

If this fails (for example, LLM error or timeout):

- `_default_next_question(...)` picks a fallback question from `DEFAULT_MAIN_QUESTIONS` for that role.


### 5.5 How answers are evaluated

`_evaluate_answer(state, user_answer)`:

- Packs:
  - role description
  - competencies
  - the actual question
  - the user answer
- Uses the LLM with a JSON schema in the prompt:
  - `score_overall` (1–5)
  - `scores_by_competency`
  - `strengths`
  - `weaknesses`
  - `follow_up_question`
- Tries to parse the response as JSON.

If anything goes wrong (bad JSON, timeout, etc.):

- It prints a debug message.
- It falls back to neutral scores (all 3s) and a generic strengths/weaknesses note.

Either way, it constructs an `AnswerEvaluation` instance and returns it.
Hence, Python codes stays in-charge of the control logic, structure & scores whereas the LLM fills in the qualitative parts of the report.

### 5.6 Final feedback design

Important design decision: final feedback is **local only**.

`_generate_final_feedback(state)`:

- Reads all evaluations from `state.evaluations`.
- Calculates:
  - average overall score
  - average score per competency
  - strongest and weakest competency (based on averages)
- Produces a markdown-style report with:
  - small overall summary
  - per-competency analysis, with simple rule-based messages:
    - if average ≥ 4: **strong**
    - if 3–4: **decent but can be clearer**
    - if < 3: **needs improvement**
  - general practice tips for the next mock interview

No LLM is called here.
This avoids problems like “model timed out at the end” and guarantees that every run ends with a clear summary.

---

## 6. Design decisions

Some key choices made while building this system:

### 6.1 Local LLM instead of cloud APIs

- Cloud keys can run out of quota or cost money.
- Using Ollama + `llama3.1` keeps everything on the laptop.

### 6.2 Separate control logic from LLM logic

Python controls:

- when the interview starts
- how many questions
- when to ask follow-ups
- when to end
- how to calculate final feedback

The LLM only generates:

- question text
- qualitative evaluation
- possible follow-up questions

### 6.3 Used JSON for scoring

- The evaluator prompt asks the LLM to return strict JSON.
- Python then parses this JSON into `AnswerEvaluation`.
- If JSON parsing fails, there is a simple fallback.

Hence scoring is more predictable and can be inspected later on.

### 6.4 Fallbacks in many places

- Intro and first question have simple defaults if the LLM is down.
- Main questions have a fixed list per role if generation fails.
- Evaluation has neutral fallback scores.
- Final feedback does not depend on LLM at all.

Therefore, the agent still works even when the local model is slow or temporarily unreachable.  
The user never gets stuck in the middle of an interview with a crash.

### 6.5 Multiple entry points (text, voice out, voice in/out)

Same core agent is reused in three ways:

- pure text
- TTS + text
- TTS + STT

Therefore, there is clear seperation between "transport" (i.e. text vs voice) and agent logic.

---