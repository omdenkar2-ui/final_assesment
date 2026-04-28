"""Anthropic LLM wrapper: MCQ generation, open-question generation, grading, and study-plan tool loop."""
from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass

from anthropic import Anthropic


MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
MAX_TOKENS = 2000


DIFFICULTY_GUIDE = {
    "easy":   "EASY = recall and definitions. Ask the student to state, name, or define a concept directly stated in the source.",
    "medium": "MEDIUM = understanding and comparison. Ask the student to explain how concepts differ, why something works, or to interpret the source.",
    "hard":   "HARD = application and analysis. Give a short scenario or example and ask the student to apply the source ideas to it, or analyze tradeoffs.",
}


@dataclass
class MCQ:
    question: str
    options: dict[str, str]
    correct: str
    topic: str


@dataclass
class OpenQuestion:
    question: str
    topic: str
    source: str


@dataclass
class GradeResult:
    score: int
    feedback: str
    source: str


def _client() -> Anthropic:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY missing. Copy .env.example to .env and paste your key."
        )
    return Anthropic()


def _extract_json(text: str) -> str:
    m = re.search(r"<json>\s*(.+?)\s*</json>", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if m:
        return m.group(1)
    raise ValueError(f"No JSON found in model output: {text[:200]}")


def _call(system: str, user: str) -> str:
    client = _client()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def generate_mcq(context: str, topic: str, difficulty: str, n: int = 5) -> list[MCQ]:
    system = (
        "You write multiple-choice quiz questions for a student. "
        "EVERY question MUST be answerable from the provided SOURCE only. "
        "Do not use outside knowledge. Do not invent facts. "
        f"Difficulty: {DIFFICULTY_GUIDE[difficulty]}\n"
        "Return ONLY a JSON array wrapped in <json>...</json> tags. "
        "Each item: {\"question\": str, \"options\": {\"A\": str, \"B\": str, \"C\": str, \"D\": str}, \"correct\": \"A\"|\"B\"|\"C\"|\"D\"}. "
        "Exactly one correct option per question. Distractors must be plausible but clearly wrong given the source."
    )
    user = (
        f"TOPIC: {topic}\n\n"
        f"SOURCE:\n{context}\n\n"
        f"Write {n} multiple-choice questions on this topic at the specified difficulty."
    )
    raw = _call(system, user)
    try:
        data = json.loads(_extract_json(raw))
    except (json.JSONDecodeError, ValueError):
        raw = _call(system + "\nOutput ONLY valid JSON inside <json></json>. No prose.", user)
        data = json.loads(_extract_json(raw))
    out = []
    for q in data:
        out.append(MCQ(
            question=q["question"],
            options={k: q["options"][k] for k in ("A", "B", "C", "D")},
            correct=q["correct"].strip().upper()[0],
            topic=topic,
        ))
    return out


def generate_open(context: str, topic: str, difficulty: str, n: int = 3) -> list[OpenQuestion]:
    system = (
        "You write open-ended short-answer questions for a student. "
        "EVERY question MUST be answerable from the provided SOURCE only. "
        f"Difficulty: {DIFFICULTY_GUIDE[difficulty]}\n"
        "For each question, also include the exact source passage that contains the answer (copied verbatim from SOURCE).\n"
        "Return ONLY a JSON array wrapped in <json>...</json> tags. "
        "Each item: {\"question\": str, \"source\": str}."
    )
    user = (
        f"TOPIC: {topic}\n\n"
        f"SOURCE:\n{context}\n\n"
        f"Write {n} open-ended questions on this topic at the specified difficulty."
    )
    raw = _call(system, user)
    try:
        data = json.loads(_extract_json(raw))
    except (json.JSONDecodeError, ValueError):
        raw = _call(system + "\nOutput ONLY valid JSON inside <json></json>.", user)
        data = json.loads(_extract_json(raw))
    return [OpenQuestion(question=q["question"], topic=topic, source=q["source"]) for q in data]


GRADE_SYSTEM = (
    "You are a fair grader of short-answer quiz responses. "
    "Compare the STUDENT_ANSWER to the SOURCE_PASSAGE for the QUESTION. "
    "Award full credit when the student expresses the same idea in their own words, even if they use entirely different terminology than the source. "
    "Evaluate semantic equivalence, not surface phrasing or keyword overlap. "
    "Only deduct points for missing concepts, factually wrong claims, or off-topic content. "
    "Score 0-10: 10 = fully correct in any phrasing; 7-9 = mostly correct, minor gaps; 4-6 = partially correct; 1-3 = mostly wrong but related; 0 = blank, off-topic, or contradicts the source.\n"
    "Return ONLY a JSON object wrapped in <json>...</json> tags: "
    "{\"score\": int 0-10, \"feedback\": str (one sentence: what was right, what was missing, what was wrong)}."
)


def grade_open(question: str, student_answer: str, source: str) -> GradeResult:
    user = (
        f"QUESTION: {question}\n\n"
        f"SOURCE_PASSAGE:\n{source}\n\n"
        f"STUDENT_ANSWER:\n{student_answer.strip() or '(blank)'}\n\n"
        "Grade the student answer."
    )
    raw = _call(GRADE_SYSTEM, user)
    try:
        data = json.loads(_extract_json(raw))
    except (json.JSONDecodeError, ValueError):
        raw = _call(GRADE_SYSTEM + "\nOutput ONLY valid JSON inside <json></json>.", user)
        data = json.loads(_extract_json(raw))
    return GradeResult(
        score=int(data["score"]),
        feedback=str(data["feedback"]),
        source=source,
    )


def run_plan_tool_loop(tool_schemas: list[dict], dispatch: dict, debug: bool = False) -> str:
    """Anthropic tool-use loop. dispatch maps tool name -> callable(**input) -> JSON-serializable result."""
    client = _client()
    system = (
        "You are a study planner. Use the provided tools to gather the student's performance data and the canonical "
        "topic list from their notes. Then produce a personalized study plan.\n"
        "RULES:\n"
        "- Only suggest topics that appear in get_notes_outline. Do NOT invent topics.\n"
        "- A topic with fewer than 3 attempts has unreliable stats; for those, schedule an assessment, do not label them weak.\n"
        "- Output the final plan as a numbered list. Each line MUST follow this exact format: "
        "`N. <Topic Name>: <count> questions, difficulty=<easy|medium|hard> — <one-sentence rationale>`. "
        "Order by priority (most important first)."
    )
    messages = [{
        "role": "user",
        "content": "Build me a personalized study plan based on my quiz history.",
    }]
    for iteration in range(6):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=tool_schemas,
            messages=messages,
        )
        if debug:
            print(f"[debug] iteration={iteration} stop_reason={resp.stop_reason}")
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                if debug:
                    print(f"[debug] tool_use {block.name}({block.input})")
                try:
                    result = dispatch[block.name](**(block.input or {}))
                except Exception as e:
                    result = {"error": str(e)}
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result),
                })
        messages.append({"role": "user", "content": tool_results})
    return "[ERROR: tool loop exceeded 6 iterations]"
