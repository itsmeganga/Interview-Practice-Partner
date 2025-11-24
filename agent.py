
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import json

from llm_backends import OllamaClient, LLMBackendError


#Data models

@dataclass
class AnswerEvaluation:
    question: str
    answer: str
    score_overall: int
    scores_by_competency: Dict[str, int]
    strengths: List[str]
    weaknesses: List[str]
    follow_up_question: Optional[str] = None





@dataclass
class InterviewState:
    role_key: str
    persona_key: str
    stage: str = "intro"  # intro -> questioning -> finished
    num_main_questions_asked: int = 0
    max_main_questions: int = 6
    last_question: Optional[str] = None
    pending_followup: bool = False
    followups_for_current: int = 0
    evaluations: List[AnswerEvaluation] = field(default_factory=list)
    conversation_history: List[Dict[str, str]] = field(default_factory=list)




#Role configurations


ROLE_CONFIG = {
    "software_engineer": {
        "display_name": "Software Engineer",
        "description": (
            "You are interviewing for a software engineering role. "
            "Focus on algorithms, system design, coding practices, and collaboration."
        ),
        "competencies": {
            "technical_knowledge": "Programming fundamentals, algorithms, data structures, system design.",
            "problem_solving": "Ability to break problems down and reason clearly.",
            "communication": "Clarity, structure, and ability to explain trade-offs.",
            "collaboration": "Teamwork, feedback handling, ownership.",
        },
    },
    "sales": {
        "display_name": "Sales Representative",
        "description": (
            "You are interviewing for a sales role. "
            "Focus on prospecting, discovery, objection handling, and closing."
        ),
        "competencies": {
            "sales_process": "Understanding of sales funnel, discovery, and qualification.",
            "objection_handling": "Handling customer concerns and pushback.",
            "communication": "Listening skills, clarity, persuasion.",
            "relationship_building": "Rapport, empathy, follow-through.",
        },
    },
    "retail_associate": {
        "display_name": "Retail Associate",
        "description": (
            "You are interviewing for a retail associate role. "
            "Focus on customer service, operations, handling pressure, and teamwork."
        ),
        "competencies": {
            "customer_service": "Helping customers, handling complaints, being approachable.",
            "operations": "Handling POS, stock, store procedures.",
            "communication": "Professional tone, clarity, empathy.",
            "reliability": "Punctuality, ownership, consistency.",
        },
    },
}



#Persona configurations

PERSONA_CONFIG = {
    "confused": {
        "display_name": "Confused User",
        "description": (
            "The candidate is often unsure what they want. "
            "Use simple language, check for understanding, and reassure them."
        ),
        "style_hint": "Be patient, use short sentences, frequently summarize what you heard.",
    },
    "efficient": {
        "display_name": "Efficient User",
        "description": (
            "The candidate prefers fast, no-nonsense interactions. "
            "Avoid small talk and keep questions concise."
        ),
        "style_hint": "Keep your questions short and focused. Limit explanations.",
    },
    "chatty": {
        "display_name": "Chatty User",
        "description": (
            "The candidate likes to talk and sometimes goes on tangents. "
            "Acknowledge their points, then gently bring them back to the question."
        ),
        "style_hint": "Be warm and conversational but still keep the interview on track.",
    },
    "edge_case": {
        "display_name": "Edge Case User",
        "description": (
            "The candidate may go off topic, give invalid inputs, or joke around. "
            "Stay polite, robust, and gently redirect them to relevant content."
        ),
        "style_hint": "Handle nonsense gracefully, clarify expectations, and steer back to the interview.",
    },
}


# Basic first questions per role for cases where LLM fails
DEFAULT_FIRST_QUESTION = {
    "software_engineer": "To start, could you tell me about a recent software project you worked on that you're proud of?",
    "sales": "To begin, can you walk me through a time when you successfully closed a difficult deal or convinced someone to say yes?",
    "retail_associate": "To start, can you describe a time when you helped a customer have a really good experience in a store or service setting?",
}



# Backup main questions for cases where LLM fails
DEFAULT_MAIN_QUESTIONS = {
    "software_engineer": [
        "Can you describe a recent software project you worked on that you're proud of?",
        "Tell me about a time you had to debug a tricky issue. How did you approach it?",
        "How do you usually break down a complex technical problem before coding?",
        "Can you describe a time when you disagreed with a teammate about a technical decision? What did you do?",
        "How do you ensure the quality and maintainability of your code?",
        "What is one system design or architecture concept you find particularly important, and why?",
    ],
    "sales": [
        "Can you tell me about a time you turned a cold lead into a successful deal?",
        "How do you usually structure your discovery questions with a new prospect?",
        "Describe a tough objection you faced and how you handled it.",
        "How do you prioritize your leads and manage your pipeline day-to-day?",
        "Tell me about a time you worked with another team to close a deal.",
        "How do you handle it when you feel you are going to miss your target?",
    ],
    "retail_associate": [
        "Can you describe a time you handled a difficult customer and what you did?",
        "How do you make sure customers feel welcomed when they enter the store?",
        "Tell me about a time you had to juggle multiple tasks at once on a busy day.",
        "How do you handle mistakes at the cash register or with inventory?",
        "Describe how you work with teammates during a hectic shift.",
        "How do you stay positive and professional during long or stressful days?",
    ],
}




#Agent implementation



class InterviewAgent:
    """
    Stateful interview agent running on top of a local LLM (Ollama + llama3.1).

    - Tracks state, memory, and evaluations
    - Asks follow-ups based on evaluation
    - Uses LLM for questions + scoring
    - Uses LOCAL logic for final feedback (no LLM -> no timeout)
    """

    def __init__(self, model: Optional[str] = None):
        self.llm = OllamaClient(model=model)

    

    #Public API

    def start_interview(
        self,
        role_key: str,
        persona_key: str,
        max_main_questions: int = 6,
    ) -> Tuple[InterviewState, str]:
        if role_key not in ROLE_CONFIG:
            raise ValueError(f"Unknown role: {role_key}")
        if persona_key not in PERSONA_CONFIG:
            raise ValueError(f"Unknown persona: {persona_key}")

        state = InterviewState(
            role_key=role_key,
            persona_key=persona_key,
            max_main_questions=max_main_questions,
        )

        intro_and_first = self._generate_intro_and_first_question(state)
        state.stage = "questioning"
        state.num_main_questions_asked = 1
        state.last_question = intro_and_first["first_question"]
        state.pending_followup = False
        state.followups_for_current = 0

        # Memory: stores intro & first question
        state.conversation_history.append(
            {"role": "assistant", "content": intro_and_first["full_message"]}
        )

        return state, intro_and_first["full_message"]


    def handle_user_turn(self, state: InterviewState, user_message: str) -> Tuple[InterviewState, str]:
        if state.stage == "finished":
            return state, "The interview is already finished. You can start a new one if you like."

        # Memory: stores user's message
        state.conversation_history.append({"role": "user", "content": user_message})

        # Evaluate answer
        evaluation = self._evaluate_answer(state, user_message)
        state.evaluations.append(evaluation)


        # 1) Asks follow-up question if it is available and limit hasn't been reached
        if evaluation.follow_up_question and state.followups_for_current < 2:
            state.pending_followup = True
            state.followups_for_current += 1
            state.last_question = evaluation.follow_up_question
            reply = (
                "Thanks, let me dig into that a bit more.\n\n"
                + evaluation.follow_up_question
            )
            state.conversation_history.append({"role": "assistant", "content": reply})
            return state, reply


        # 2) Next main question if limit hasn't been reached
        if state.num_main_questions_asked < state.max_main_questions:
            next_q = self._generate_next_question(state)
            state.pending_followup = False
            state.followups_for_current = 0
            state.num_main_questions_asked += 1
            state.last_question = next_q
            state.conversation_history.append({"role": "assistant", "content": next_q})
            return state, next_q


        # 3) Complete the interview and provide feedback report
        state.stage = "finished"
        feedback = self._generate_final_feedback(state)
        state.conversation_history.append({"role": "assistant", "content": feedback})
        return state, feedback



    #Helper functions


    def _build_system_prompt(self, state: InterviewState) -> str:
        role_conf = ROLE_CONFIG[state.role_key]
        persona_conf = PERSONA_CONFIG[state.persona_key]

        return (
            "You are an expert interviewer AI.\n\n"
            f"ROLE CONTEXT:\n{role_conf['description']}\n\n"
            "COMPETENCIES:\n"
            + "\n".join(
                f"- {name}: {desc}"
                for name, desc in role_conf["competencies"].items()
            )
            + "\n\n"
            "CANDIDATE PERSONA:\n"
            f"{persona_conf['display_name']}: {persona_conf['description']}\n\n"
            f"STYLE HINT: {persona_conf['style_hint']}\n\n"
            "General rules:\n"
            "- Ask one question at a time.\n"
            "- Be encouraging but honest.\n"
            "- Stay within the interview context; if the candidate goes off topic, gently redirect.\n"
            "- Keep responses concise unless the candidate clearly needs more guidance.\n"
            "- Use the conversation so far as MEMORY; avoid repeating the same topic.\n"
        )

    def _generate_intro_and_first_question(self, state: InterviewState) -> Dict[str, str]:
        role_conf = ROLE_CONFIG[state.role_key]
        persona_conf = PERSONA_CONFIG[state.persona_key]
        system_prompt = self._build_system_prompt(state)

        user_prompt = (
            "Start the interview.\n"
            "1) Briefly explain how the interview will work (1-2 sentences).\n"
            "2) Adapt the tone to the candidate persona.\n"
            "3) Then ask the FIRST substantive interview question only.\n"
            "4) Do not answer the question yourself.\n\n"
            f"Role: {role_conf['display_name']}\n"
            f"Persona: {persona_conf['display_name']}\n"
        )

        try:
            content = self.llm.chat(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            first_question = lines[-1] if lines else content
            return {"full_message": content, "first_question": first_question}
        except LLMBackendError as e:
            # Fallback: simple intro + first question
            print(f"[DEBUG] Intro LLM error, using fallback intro: {e}")
            dq = DEFAULT_FIRST_QUESTION.get(
                state.role_key,
                "To begin, can you briefly introduce yourself and your background for this role?",
            )
            intro = (
                f"Hi, thanks for taking the time to practice a {role_conf['display_name']} interview.\n"
                f"I'll ask you around {state.max_main_questions} questions and may follow up where needed.\n\n"
                f"{dq}"
            )
            return {"full_message": intro, "first_question": dq}


    def _summarize_previous_answers(self, state: InterviewState) -> str:
        if not state.evaluations:
            return "No previous answers yet."

        parts = []
        for idx, ev in enumerate(state.evaluations, start=1):
            parts.append(
                f"Q{idx}: {ev.question}\n"
                f"Candidate answer summary: overall score {ev.score_overall}/5. "
                f"Strengths: {', '.join(ev.strengths) if ev.strengths else 'None'}; "
                f"Weaknesses: {', '.join(ev.weaknesses) if ev.weaknesses else 'None'}."
            )
        return "\n\n".join(parts)

    def _compute_competency_focus_order(self, state: InterviewState) -> List[str]:
        role_conf = ROLE_CONFIG[state.role_key]
        comp_names = list(role_conf["competencies"].keys())

        if not state.evaluations:
            return comp_names

        totals = {name: 0.0 for name in comp_names}
        counts = {name: 0 for name in comp_names}

        for ev in state.evaluations:
            for name, val in ev.scores_by_competency.items():
                if name in totals:
                    totals[name] += float(val)
                    counts[name] += 1

        avgs = {}
        for name in comp_names:
            if counts[name] > 0:
                avgs[name] = totals[name] / counts[name]
            else:
                avgs[name] = 3.0

        return sorted(comp_names, key=lambda n: avgs[n])  # weakest first



    def _default_next_question(self, state: InterviewState) -> str:
        """
        Fallback if LLM can't generate the next question.
        We pick a reasonable hard-coded question for the role.
        """
        role_key = state.role_key
        questions = DEFAULT_MAIN_QUESTIONS.get(role_key)
        if not questions:
            return "Could you tell me more about how you would approach this role day to day?"

        # state.num_main_questions_asked
        idx = state.num_main_questions_asked
        if idx < len(questions):
            return questions[idx]
        else:
            return questions[-1]

    def _generate_next_question(self, state: InterviewState) -> str:
        system_prompt = self._build_system_prompt(state)
        role_conf = ROLE_CONFIG[state.role_key]

        history_summary = self._summarize_previous_answers(state)
        focus_order = self._compute_competency_focus_order(state)

        user_prompt = (
            "You are in the middle of a structured interview.\n"
            "Use BOTH the conversation history and the evaluation summary below to pick a GOOD NEXT question.\n"
            "- The next main question should logically follow from what the candidate has already said.\n"
            "- Avoid repeating the same topic or asking nearly identical questions.\n"
            "- Prefer to focus on the competencies that appear WEAKER so far (earlier in this list):\n"
            f"  Priority competencies (weakest first): {', '.join(focus_order)}\n"
            "- Ask exactly ONE question.\n"
            "- Do NOT explain what you are doing. Just ask the next question.\n\n"
            "INTERVIEW EVALUATION SUMMARY:\n"
            f"{history_summary}\n\n"
            f"Role: {role_conf['display_name']}\n"
        )

        messages = list(state.conversation_history)
        messages.append({"role": "user", "content": user_prompt})

        try:
            content = self.llm.chat(
                system_prompt=system_prompt,
                messages=messages,
            )
            return content.strip()
        except LLMBackendError as e:
            print(f"[DEBUG] Next-question LLM error, using fallback question: {e}")
            return self._default_next_question(state)

    def _evaluate_answer(self, state: InterviewState, user_answer: str) -> AnswerEvaluation:
        role_conf = ROLE_CONFIG[state.role_key]
        competencies = role_conf["competencies"]
        question = state.last_question or "[unknown question]"

        system_prompt = (
            "You are an interview evaluator AI.\n"
            "Given an interview question and the candidate's answer, "
            "evaluate the answer and optionally propose a follow-up question.\n"
            "You MUST respond with a STRICT JSON object, no extra text.\n\n"
            "JSON schema:\n"
            "{\n"
            '  \"score_overall\": integer,  # 1-5\n'
            '  \"scores_by_competency\": { \"<name>\": integer },\n'
            '  \"strengths\": [string],\n'
            '  \"weaknesses\": [string],\n'
            '  \"follow_up_question\": string | null\n'
            "}\n"
        )

        user_prompt = (
            f"ROLE DESCRIPTION:\n{role_conf['description']}\n\n"
            "COMPETENCIES:\n"
            + "\n".join(
                f"- {name}: {desc}"
                for name, desc in competencies.items()
            )
            + "\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CANDIDATE ANSWER:\n{user_answer}\n\n"
            "Instructions:\n"
            "- Be honest but fair; assume this is a mock interview.\n"
            "- score_overall must be between 1 and 5.\n"
            "- scores_by_competency must include ALL listed competencies.\n"
            "- follow_up_question should be a single, clear question, or null if not needed.\n"
        )

        try:
            raw = self.llm.chat(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw_str = raw.strip()
            start = raw_str.find("{")
            end = raw_str.rfind("}")
            if start != -1 and end != -1 and end > start:
                json_str = raw_str[start : end + 1]
            else:
                json_str = raw_str
            data = json.loads(json_str)
        except Exception as e:
            # Neutral fallback in case of any issues
            print(f"[DEBUG] Evaluation LLM error, using neutral scores: {e}")
            data = {
                "score_overall": 3,
                "scores_by_competency": {name: 3 for name in competencies.keys()},
                "strengths": ["Could not parse detailed strengths."],
                "weaknesses": ["Could not parse detailed weaknesses."],
                "follow_up_question": None,
            }

        score_overall = int(data.get("score_overall", 3))
        sbc = data.get("scores_by_competency", {})
        scores_by_competency = {
            name: int(sbc.get(name, 3)) for name in competencies.keys()
        }

        strengths = data.get("strengths", [])
        weaknesses = data.get("weaknesses", [])
        follow_up_question = data.get("follow_up_question", None)

        if isinstance(follow_up_question, str):
            follow_up_question = follow_up_question.strip()
            if not follow_up_question:
                follow_up_question = None
        else:
            follow_up_question = None

        return AnswerEvaluation(
            question=question,
            answer=user_answer,
            score_overall=score_overall,
            scores_by_competency=scores_by_competency,
            strengths=strengths,
            weaknesses=weaknesses,
            follow_up_question=follow_up_question,
        )

    def _generate_final_feedback(self, state: InterviewState) -> str:
        """
        Generate final feedback using local logic.
        """
        role_conf = ROLE_CONFIG[state.role_key]

        if not state.evaluations:
            return (
                "We didn't capture any answers, so there's no feedback yet. "
                "Try running another interview."
            )

        role_comps = list(role_conf["competencies"].keys())

        # Gather overall scores
        overall_scores = [ev.score_overall for ev in state.evaluations]
        overall_avg = sum(overall_scores) / len(overall_scores)

        # Per-competency averages
        totals = {c: 0.0 for c in role_comps}
        counts = {c: 0 for c in role_comps}

        for ev in state.evaluations:
            for name, val in ev.scores_by_competency.items():
                if name in totals:
                    totals[name] += float(val)
                    counts[name] += 1

        comp_avgs: Dict[str, Optional[float]] = {}
        for name in role_comps:
            if counts[name] > 0:
                comp_avgs[name] = totals[name] / counts[name]
            else:
                comp_avgs[name] = None

        # Determine strongest & weakest
        comps_with_data = {k: v for k, v in comp_avgs.items() if v is not None}
        strongest = None
        weakest = None
        if comps_with_data:
            strongest = max(comps_with_data, key=comps_with_data.get)
            weakest = min(comps_with_data, key=comps_with_data.get)

        lines: List[str] = []
        lines.append(f"# Interview Feedback – {role_conf['display_name']}")
        lines.append("")
        lines.append("## Overall summary")
        lines.append(
            f"- You answered **{len(state.evaluations)}** questions in this mock interview."
        )
        lines.append(
            f"- Your overall average score across questions is **{overall_avg:.1f} / 5**."
        )

        if overall_avg >= 4.0:
            lines.append(
                "- Overall, you are performing **strongly** for this role. With a bit more polishing, you can be very confident in real interviews."
            )
        elif overall_avg >= 3.0:
            lines.append(
                "- Overall, you are doing **reasonably well**, but there are a few areas where focusing your preparation will lift your performance."
            )
        else:
            lines.append(
                "- Overall, this attempt suggests there is **room for improvement**, which is exactly what mock interviews are for. Treat this as a starting baseline."
            )

        if strongest:
            lines.append(
                f"- Your strongest observed competency seems to be **{strongest}**."
            )
        if weakest:
            lines.append(
                f"- Your weakest observed competency seems to be **{weakest}**. "
                "Spending extra time here will have the biggest impact."
            )

        lines.append("")

        # Per-competency breakdown
        lines.append("## Competency-wise feedback (1–5)")
        for name in role_comps:
            desc = role_conf["competencies"][name]
            avg = comp_avgs[name]

            lines.append(f"### {name}")
            lines.append(f"_What it means_: {desc}")

            if avg is None:
                lines.append("- Score: not enough data from your answers.\n")
                continue

            lines.append(f"- **Average score**: {avg:.1f} / 5")

            # Simple rule-based comments
            if avg >= 4.0:
                lines.append(
                    "- **Strengths**: You consistently demonstrated this competency. Keep doing what you’re doing here."
                )
                lines.append(
                    "- **Improvement tip**: Try to add 1–2 specific examples with measurable impact when you answer, so it sounds even more compelling."
                )
            elif avg >= 3.0:
                lines.append(
                    "- **Strengths**: You showed basic capability, but it can be clearer or more structured."
                )
                lines.append(
                    "- **Improvement tip**: Before answering, take a second to structure your response (situation → action → result) and highlight your personal contribution."
                )
            else:
                lines.append(
                    "- **Strengths**: There are some good points, but they didn’t always come through clearly."
                )
                lines.append(
                    "- **Improvement tip**: Prepare 1–2 stories from your past experience that clearly demonstrate this competency, and practice telling them out loud."
                )

            lines.append("")

        # Concrete practice suggestions
        lines.append("## How to practice for your next interview")
        lines.append(
            "- Pick **2–3 questions** that you struggled with and rewrite your answers in bullet points (situation, actions, results)."
        )
        lines.append(
            "- Record yourself answering those questions out loud and listen back once. Notice where you ramble or skip important details."
        )
        lines.append(
            "- For each competency that scored below **3.0**, prepare at least **one strong STAR story** (Situation–Task–Action–Result)."
        )
        lines.append(
            "- Repeat a similar mock interview and compare your new scores against this run to track your progress."
        )

        return "\n".join(lines)
