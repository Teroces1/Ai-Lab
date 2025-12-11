"""
OllamaLLM helper class for simple scripted and conversational usage with Ollama.

Install:
    pip install ollama

Notes:
- This code assumes an Ollama server is running locally (default http://localhost:11434).
- Model options passed via set_model_settings or per-call kwargs are forwarded to client.chat.
"""

import json
import os
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Union

openai_api_key = "API_KEY"

from ollama import Client, ResponseError  # pip install ollama
try:
    from chatgpt_llm import ChatGPT
except ImportError:
    ChatGPT = None

CHAT_SYSTEM_PROMPT = (
    "You are a concise, encouraging STEM tutor. Answer clearly and, when helpful, use the "
    "latest practice quiz data provided to ground your answers. If the user references a "
    "quiz or asks for remediation, summarize what they missed and guide them."
)


Message = Dict[str, str]  # e.g. {"role": "user", "content": "Hello"}


class OllamaLLM:
    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        default_settings: Optional[Dict[str, Any]] = None,
    ):
        """
        model: name of the pulled model (e.g. "gemma3")
        host: ollama host URL, defaults to local Ollama daemon
        default_settings: mapping of default LLM settings (temperature, max_tokens, etc.)
        """
        self.model = model
        self.client = Client(host=host)
        self.default_settings: Dict[str, Any] = default_settings or {}
        # The main conversation data stored on the instance (list of Message dicts)
        self.conversation: List[Message] = []

    # ------------------------
    # Utilities
    # ------------------------
    def set_model_settings(self, **settings: Any) -> None:
        """Set/replace default LLM settings that will be forwarded to calls."""
        self.default_settings = settings.copy()

    def get_conversation(self) -> List[Message]:
        """Return a deep copy of the current main conversation."""
        return deepcopy(self.conversation)

    def clear_conversation(self) -> None:
        """Clear the stored main conversation."""
        self.conversation = []

    def save_conversation(self, filepath: str) -> None:
        """Save the main conversation to a JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.conversation, f, ensure_ascii=False, indent=2)

    def load_conversation(self, filepath: str) -> None:
        """Load main conversation from a JSON file (replaces current conversation)."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        # basic validation: ensure it's a list of dicts with role/content
        if not isinstance(data, list):
            raise ValueError("Conversation file must contain a list of messages.")
        self.conversation = data

    # ------------------------
    # Helpers for message formatting
    # ------------------------
    @staticmethod
    def _normalize_context_to_messages(
        context: Optional[Union[str, List[Message]]],
        system: Optional[str] = None,
    ) -> List[Message]:
        """
        Convert context into a list of messages.
        - If context is a list, it is assumed to be already in message format and returned (deepcopied).
        - If context is a string, it becomes a single system message (role="system") to provide context that is neither user nor assistant.
        - system param can also add a system message (it will be appended before other messages from context string).
        """
        out: List[Message] = []
        if system:
            out.append({"role": "system", "content": system})
        if context:
            if isinstance(context, list):
                out.extend(deepcopy(context))
            elif isinstance(context, str):
                # Treat plain text context as a system-style context note
                out.append({"role": "system", "content": context})
            else:
                raise ValueError("context must be either None, a string, or a list of messages.")
        return out

    @staticmethod
    def _extract_content_from_resp(resp_obj: Any) -> str:
        """
        Try to extract assistant text from a response object returned by the client.
        This handles both attribute-style and dict-style responses.
        """
        # attribute style
        if hasattr(resp_obj, "message") and hasattr(resp_obj.message, "content"):
            return resp_obj.message.content
        # dict style
        if isinstance(resp_obj, dict):
            # common nesting
            m = resp_obj.get("message") or resp_obj.get("choices") or {}
            if isinstance(m, dict) and "content" in m:
                return m["content"]
        # fallback: string conversion
        return str(resp_obj)

    # ------------------------
    # Single-shot generator (NOT touching main conversation)
    # ------------------------
    def generate(
        self,
        prompt: str,
        context: Optional[Union[str, List[Message]]] = None,
        system: Optional[str] = None,
        stream: bool = False,
        **call_kwargs: Any,
    ) -> Union[str, Generator[str, None, str]]:
        """
        Run a single prompt without modifying the stored main conversation.

        prompt: the user prompt (string)
        context: optional; either
                 - a list of messages [{"role":"user"|"assistant"|"system","content":...}, ...], or
                 - a plain string that will be included as a system message (explicit context)
        system: optional system message to include in addition to `context` (if any)

        stream: if True, returns a generator that yields text fragments as they arrive;
                the generator will return the final assembled string when it finishes.
                If False, returns the final string.

        call_kwargs: any additional ollama client.chat kwargs (e.g. temperature, max_tokens).
                     If not given, the instance's default_settings are used.
        """
        # build messages for this single-shot call (do NOT touch self.conversation)
        ctx_messages = self._normalize_context_to_messages(context=context, system=system)
        messages = ctx_messages + [{"role": "user", "content": prompt}]

        # merge settings: per-call kwargs override defaults
        settings = {**self.default_settings, **call_kwargs}

        try:
            if stream:
                # streaming generator
                def _stream_gen():
                    assembled = ""
                    for part in self.client.chat(self.model, messages=messages, stream=True, **settings):
                        # try to get the incremental content
                        try:
                            text = self._extract_content_from_resp(part)
                        except Exception:
                            text = str(part)
                        assembled += text
                        yield text
                    # generator return value (PEP 380) not directly usable by caller; return assembled via StopIteration
                    return assembled

                return _stream_gen()
            else:
                resp = self.client.chat(self.model, messages=messages, **settings)
                return self._extract_content_from_resp(resp)
        except ResponseError as e:
            raise
        except Exception as e:
            raise

    # ------------------------
    # Conversational chat (uses and updates main conversation)
    # ------------------------
    def chat(
        self,
        user_message: str,
        stream: bool = True,
        add_to_conversation: bool = True,
        system: Optional[str] = None,
        **call_kwargs: Any,
    ) -> Union[str, Generator[str, None, str]]:
        """
        Conversational method: uses this instance's stored main conversation as context.

        user_message: text from the user
        stream: if True, returns a generator yielding partial strings as they arrive.
                If False, returns final assistant string.
        add_to_conversation: if True (default), the user message and the assistant reply
                             are appended to the stored conversation after the call completes.
        system: optional system message to include for this call only (won't be appended to conversation unless you choose to).
        call_kwargs: forwarded to ollama client.chat (temperature, max_tokens, etc.).
        """
        # Build call messages: copy stored conversation, then optional system, then the user message
        base_conv = deepcopy(self.conversation)
        system_and_ctx = self._normalize_context_to_messages(context=None, system=system)
        messages = base_conv + system_and_ctx + [{"role": "user", "content": user_message}]

        settings = {**self.default_settings, **call_kwargs}

        try:
            if stream:
                # streaming generator that also assembles final text and appends to conversation if requested
                def _stream_gen():
                    assembled = ""
                    try:
                        for part in self.client.chat(self.model, messages=messages, stream=True, **settings):
                            try:
                                text = self._extract_content_from_resp(part)
                            except Exception:
                                text = str(part)
                            assembled += text
                            yield text
                    except Exception:
                        # propagate exception to caller
                        raise
                    finally:
                        # after the streaming finishes, append to conversation if requested
                        if add_to_conversation:
                            # append the user message and the assistant reply
                            self.conversation.append({"role": "user", "content": user_message})
                            self.conversation.append({"role": "assistant", "content": assembled})
                    return assembled

                return _stream_gen()
            else:
                resp = self.client.chat(self.model, messages=messages, **settings)
                assistant_text = self._extract_content_from_resp(resp)
                if add_to_conversation:
                    self.conversation.append({"role": "user", "content": user_message})
                    self.conversation.append({"role": "assistant", "content": assistant_text})
                return assistant_text
        except ResponseError:
            raise
        except Exception:
            raise

def _build_llm() -> Union["OllamaLLM", "ChatGPT"]:
    """
    Choose which LLM backend to use.
    - If OPENAI_API_KEY is set, use ChatGPT with that key (requires `pip install openai`).
    - Otherwise, fall back to the local Ollama model defined via OLLAMA_MODEL (or default).
    """
    
    if openai_api_key:
        if ChatGPT is None:
            raise ImportError("ChatGPT backend requested but dependency is missing. Install `openai`.")
        openai_model = os.getenv("OPENAI_MODEL", "gpt-5.1")
        print("using gpt")
        return ChatGPT(api_key=openai_api_key, model=openai_model)

    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    return OllamaLLM(model=ollama_model)


llm = _build_llm()


# ------------------------
# Quiz data structures
# ------------------------
@dataclass
class QuizQuestion:
    id: str
    topic: str
    question: str
    options: List[str]
    answer: str
    explanation: Optional[str] = None


@dataclass
class QuizRecord:
    id: str
    topic: str
    questions: List[QuizQuestion]
    created_at: float = field(default_factory=time.time)
    graded: bool = False
    responses: List[Dict[str, Any]] = field(default_factory=list)
    score: Optional[float] = None
    include_explanations: bool = True
    mode: str = "practice"


quiz_history: List[QuizRecord] = []


def strip_think_tags(text: str) -> str:
    """Remove <think> wrappers if the model emits them."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


def _parse_delimited(text: str, expected: int) -> List[str]:
    cleaned = strip_think_tags(text)
    parts = [p.strip() for p in cleaned.split("|") if p.strip()]
    if len(parts) < expected:
        raise ValueError(f"Expected at least {expected} parts but got {len(parts)} from LLM output: {cleaned}")
    return parts

forceSplitGeneration = False

def generate_question(topic: str, include_explanation: bool = True) -> QuizQuestion:
    """
    Generate a single multiple-choice question. If include_explanation is False,
    skip the explanation to make generation faster.
    """
    question_id = str(uuid.uuid4())
    if forceSplitGeneration:
        if include_explanation:
            raise NotImplementedError("Forced split, with explanation has not been implemented yet")
        else:
            question_text = llm.generate(f"Create 1 practice question about {topic}.\nRespond ONLY with the question, NO OTHER TEXT, NO MARKDOWN. BE CREATIVE. Do not use calculus unless specified.", system="Ensure questions are properly worded, and respond in the correct format.")
            print("\n\nquestion: ",question_text)
            correct = llm.generate(f"Find the answer to the following physics question: {question_text}\nRespond ONLY with the answer and any units with as few words as possible, NO OTHER TEXT NOR MARKDOWN.", system="Ensure all math done is correct. You may think/ calculate the answer by wrapping any text inside <think> </think> tags. Any text wrapped inside of <think> </think> tags will not be counted as part of the final response. make sure the final response (outside of the think tags) contains ONLY THE ANSWER.")
            print("\n\ncorrect:",correct)
            correct = strip_think_tags(correct)
            # wrongs = llm.generate(f"Generate 3 incorrect answers to the following physics question: {question_text}. Here is the RIGHT answer, generate 3 similar but WRONG answers to it: {correct}. Respond in the same style and units (unless a wrong answer uses different units to be wrong). DO NOT ADD ANY ADDITIONAL MARKDOWN NOR TEXT. Respond with with each wrong answer with a pipe-delimited format. example: \"5 m/s | 6 m/s | 8 m/s^2\"", system="Make sure wrong answers are believable, use similar units AND FORMAT to the correct answer. Use the required pipe-delimited format.")
            # print("wrongs: ",wrongs)
            # wrong1, wrong2, wrong3 = wrongs.split("|")
            wrong1 = llm.generate(f"Generate 1 incorrect answer to the following physics question: {question_text}. Here is the RIGHT answer, generate a similar but WRONG answer to it: {correct}. Respond in the same style and units (unless the wrong answer uses different units to be wrong). RESPOND ONLY WITH THE WRONG ANSWER. DO NOT ADD ANY ADDITIONAL MARKDOWN NOR TEXT.", system="Make sure the wrong answer is believable, use similar units AND FORMAT to the correct answer.")
            print("\n\nwrong1:",wrong1)
            wrong2 = llm.generate(f"Generate 1 incorrect answer to the following physics question: {question_text}. Here is the RIGHT answer, generate a similar but WRONG answer to it: {correct}. The wrong answer must be different from: {wrong1}. Respond in the same style and units (unless the wrong answer uses different units to be wrong). RESPOND ONLY WITH THE WRONG ANSWER. DO NOT ADD ANY ADDITIONAL MARKDOWN NOR TEXT.", system="Make sure the wrong answer is believable, use similar units AND FORMAT to the correct answer.")
            print("\n\nwrong2:",wrong2)
            wrong3 = llm.generate(f"Generate 1 incorrect answer to the following physics question: {question_text}. Here is the RIGHT answer, generate a similar but WRONG answer to it: {correct}. The wrong answer must be different from: {wrong1} and {wrong2}. Respond in the same style and units (unless the wrong answer uses different units to be wrong). RESPOND ONLY WITH THE WRONG ANSWER. DO NOT ADD ANY ADDITIONAL MARKDOWN NOR TEXT.", system="Make sure the wrong answer is believable, use similar units AND FORMAT to the correct answer.")
            print("\n\nwrong3:",wrong3)
            explanation = None
    else:
        if include_explanation:
            resp = llm.generate(
                f"Create 1 practice question about {topic}. Respond as:\n"
                "QUESTION | EXPLANATION (2-4 sentences, no '|') | CORRECT | WRONG1 | WRONG2 | WRONG3\n"
                "No markdown. Keep numbers realistic and include units when relevant.\n"
                "USE PRACTICAL EXAMPLES like military and civilian applications. Do not use calculus unless specified.\n",
                f"Try to use some of the following numbers in the question (making sure to use good numbers depending on the context). this is done to ensure randomized numbers in problems, but feel free to slightly change any numbers to fit problems better: {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}",
                system="Answer directly in the required pipe-delimited format only.",
            )
            parts = _parse_delimited(resp, expected=6)
            question_text, explanation, correct, wrong1, wrong2, wrong3 = parts[:6]
        else:
            resp = llm.generate(
                f"Create a short, clear practice question about {topic}. "
                "Respond as QUESTION | CORRECT | WRONG1 | WRONG2 | WRONG3. "
                "Do not add explanations or extra punctuation.\n"
                "USE PRACTICAL EXAMPLES like military and civilian applications. Do not use calculus unless specified.\n",
                f"Try to use some of the following numbers in the question (making sure to use good numbers depending on the context). this is done to ensure randomized numbers in problems, but feel free to slightly change any numbers to fit problems better: {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,25)*5}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}, {random.randint(1,1500)/10}",
                system="Return only the pipe-delimited fields. Keep reasoning minimal for speed.",
            )
            parts = _parse_delimited(resp, expected=5)
            question_text = parts[0]
            explanation = None
            correct, wrong1, wrong2, wrong3 = parts[1:5]

    options = [correct, wrong1, wrong2, wrong3]
    random.shuffle(options)

    return QuizQuestion(
        id=question_id,
        topic=topic,
        question=question_text,
        options=options,
        answer=correct,
        explanation=explanation,
    )


def generate_explanation(question: str, answer: str) -> str:
    """Generate a lightweight explanation for a given question/answer pair."""
    resp = llm.generate(
        f"Briefly explain (in 3-4 sentences) why the correct answer to the following is {answer}:\n{question}\n"
        "Include units and key equations if needed, but keep it concise.\n"
        "USE PRACTICAL EXAMPLES like military and civilian applications.",
        system="Keep the explanation short and focused. No markdown needed.",
    )
    return strip_think_tags(resp)


from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import random

# Initialize Flask App
app = Flask(__name__)


def serialize_question(q: QuizQuestion, include_answer: bool = False) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "id": q.id,
        "topic": q.topic,
        "question": q.question,
        "options": q.options,
        "explanation": q.explanation,
    }
    if include_answer:
        data["answer"] = q.answer
    return data


def serialize_record(record: QuizRecord, include_answers: bool = False) -> Dict[str, Any]:
    return {
        "id": record.id,
        "topic": record.topic,
        "createdAt": record.created_at,
        "graded": record.graded,
        "score": record.score,
        "includeExplanations": record.include_explanations,
        "mode": record.mode,
        "questions": [serialize_question(q, include_answer=include_answers) for q in record.questions],
        "responses": record.responses,
    }


def find_quiz_record(quiz_id: str) -> Optional[QuizRecord]:
    for rec in quiz_history:
        if rec.id == quiz_id:
            return rec
    return None


def build_quiz_context(max_questions: int = 6) -> str:
    max_questions = 1
    """Summarize the latest quiz so the chat endpoint can ground answers."""
    if not quiz_history:
        return "No quiz history has been recorded yet."
    latest = quiz_history[-1]
    lines = [
        f"Latest practice quiz topic: {latest.topic}",
        f"Questions: {len(latest.questions)}, graded: {latest.graded}, explanations included: {latest.include_explanations}",
    ]
    if latest.graded and latest.responses:
        pct = int((latest.score or 0) * 100)
        lines.append(f"User score: {pct}% ({sum(1 for r in latest.responses if r.get('isCorrect'))}/{len(latest.responses)})")
        for entry in latest.responses[:max_questions]:
            lines.append(
                f"Q: {entry.get('question')[:140]} | user chose: {entry.get('selected')} | "
                f"correct: {entry.get('correctAnswer')} | is_correct: {entry.get('isCorrect')}"
            )
    else:
        lines.append("Quiz not graded yet; remind the user to submit or grade it first.")
    return "\n".join(lines)


def practice_quiz_stream(topic: str, count: int, include_explanations: bool):
    """Stream progress updates while questions are generated."""
    record = QuizRecord(
        id=str(uuid.uuid4()),
        topic=topic,
        questions=[],
        include_explanations=include_explanations,
    )

    for idx in range(count):
        progress_payload = {
            "type": "progress",
            "current": idx + 1,
            "total": count,
            "status": f"Generating {idx + 1}/{count} questions...",
        }
        yield json.dumps(progress_payload) + "\n"

        try:
            question = generate_question(topic, include_explanation=include_explanations)
            record.questions.append(question)
        except Exception as exc:
            yield json.dumps({"type": "error", "message": f"Failed on question {idx + 1}: {exc}"}) + "\n"
            return

    quiz_history.append(record)
    # Keep history small
    quiz_history[:] = quiz_history[-10:]

    completion_payload = {
        "type": "complete",
        "quizId": record.id,
        "topic": topic,
        "includeExplanations": include_explanations,
        "questions": [serialize_question(q, include_answer=False) for q in record.questions],
    }
    yield json.dumps(completion_payload) + "\n"


@app.route('/')
def home():
    """Serves the frontend HTML page."""
    return render_template('index.html')


@app.route('/api/quiz/practice', methods=['POST'])
def start_practice_quiz():
    """Start generating a multi-question practice quiz with progress updates."""
    data = request.json or {}
    topic = data.get("topic", "General science")
    count = int(data.get("count", 5))
    count = max(5, min(10, count))
    include_explanations = not data.get("skipExplanations", False)

    generator = practice_quiz_stream(topic, count, include_explanations)
    return Response(stream_with_context(generator), mimetype="application/x-ndjson")


@app.route('/api/quiz/grade', methods=['POST'])
def grade_quiz():
    """Grade a completed quiz and optionally attach explanations."""
    data = request.json or {}
    quiz_id = data.get("quizId")
    responses = data.get("responses") or []
    explain_wrong_only = data.get("explainWrongOnly", True)
    include_explanations = data.get("includeExplanations", True)

    record = find_quiz_record(quiz_id)
    if not record:
        return jsonify({"error": "Quiz not found"}), 404

    question_lookup = {q.id: q for q in record.questions}
    response_map = {entry.get("questionId"): entry.get("selected") for entry in responses}

    results = []
    correct_count = 0

    for q in record.questions:
        selected = response_map.get(q.id)
        is_correct = selected == q.answer

        if include_explanations and (q.explanation is None) and (not explain_wrong_only or not is_correct):
            q.explanation = generate_explanation(q.question, q.answer)

        results.append(
            {
                "questionId": q.id,
                "question": q.question,
                "options": q.options,
                "selected": selected,
                "correctAnswer": q.answer,
                "isCorrect": is_correct,
                "explanation": q.explanation,
            }
        )
        if is_correct:
            correct_count += 1

    total_questions = len(record.questions) or 1
    record.responses = results
    record.score = correct_count / total_questions
    record.graded = True

    payload = {
        "quizId": record.id,
        "score": record.score,
        "correct": correct_count,
        "total": total_questions,
        "results": results,
    }
    return jsonify(payload)


@app.route('/api/quiz/history', methods=['GET'])
def get_quiz_history():
    """Return recent quizzes for the profile and chat context."""
    recent = [serialize_record(rec, include_answers=True) for rec in quiz_history[-5:]]
    return jsonify({"history": recent})


@app.route('/api/profile', methods=['GET'])
def get_profile():
    """Compute lightweight profile insights based on quiz history."""
    completed = [rec for rec in quiz_history if rec.graded]
    total_quizzes = len(completed)
    total_questions = sum(len(rec.questions) for rec in completed)
    total_correct = sum(sum(1 for r in rec.responses if r.get("isCorrect")) for rec in completed)
    accuracy = (total_correct / total_questions) if total_questions else 0

    topic_breakdown: Dict[str, Dict[str, int]] = {}
    for rec in completed:
        stats = topic_breakdown.setdefault(rec.topic, {"correct": 0, "total": 0})
        for r in rec.responses:
            stats["total"] += 1
            if r.get("isCorrect"):
                stats["correct"] += 1

    focus = []
    for topic, stats in topic_breakdown.items():
        if stats["total"] == 0:
            continue
        pct = stats["correct"] / stats["total"]
        focus.append({"topic": topic, "accuracy": pct, "missed": stats["total"] - stats["correct"]})
    focus.sort(key=lambda x: x["accuracy"])

    return jsonify(
        {
            "totalQuizzes": total_quizzes,
            "totalQuestions": total_questions,
            "accuracy": accuracy,
            "focusAreas": focus[:3],
        }
    )


@app.route('/api/chat', methods=['POST'])
def chat_endpoint():
    """Streams the LLM response back to the client, grounded with quiz history."""
    data = request.json or {}
    user_prompt = data.get('message', '')

    def generate_stream():
        system_context = CHAT_SYSTEM_PROMPT + "\n\nUSE PRACTICAL EXAMPLES like military and civilian applications.\n\nQuiz history:\n" + build_quiz_context()
        gen = llm.chat(user_prompt, stream=True, system=system_context)
        
        for chunk in gen:
            yield chunk

    return Response(stream_with_context(generate_stream()), mimetype='text/plain')

if __name__ == '__main__':
    print("Starting Physics Tutor Server...")
    print("Go to http://127.0.0.1:5000 in your browser.")
    app.run(debug=True, port=5000)


# if __name__ == "__main__":
#     print(generateQuestin("kinematics"))
    
# """# Quick demo (non-streaming)
#     llm = OllamaLLM(model="gemma3:1b")  # change to your model name
#     # single-shot generate (does NOT affect llm.conversation)
#     out = llm.generate("Write a 2-line poem about rockets.", context="Short poem for a school poster.", stream=False)
#     print("GENERATE (single-shot):\n", out)

#     # conversational chat (streaming)
#     gen = llm.chat("Hi there — can you tell me a joke about math?", stream=True)
#     # generator yields partial text pieces; print as they arrive
#     print("\nCHAT (streamed):")
#     assembled = ""
#     for chunk in gen:
#         print(chunk, end="", flush=True)
#         assembled += chunk
#     print("\n---\nAssembled:", assembled)

#     # save conversation
#     llm.save_conversation("conv.json")
#     print("Saved conversation length:", len(llm.get_conversation()))"""
