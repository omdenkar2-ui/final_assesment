"""QuizForge — terminal study tool. Entry point and REPL."""
from __future__ import annotations
import argparse
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

import adaptive
import llm
import tools_plan
from rag import build_index, chunk_sections
from topics import parse_sections, topic_titles

BANNER = """
QuizForge — your notes, your quiz.
Commands: /quiz   /quiz open   /stats   /plan   /help   /exit
"""

HELP = """
/quiz         5 multiple-choice questions on a topic you pick.
/quiz open    3 open-ended questions, graded by the LLM.
/stats        Per-topic attempts, average, and current difficulty.
/plan         Generate a personalized study plan from your history.
/help         Show this help.
/exit         Quit.
"""


def _pick_topic(topics: list[str], state: dict, prompt: str = "Pick a topic") -> str | None:
    print(f"\n{prompt}:")
    for i, t in enumerate(topics, 1):
        diff = adaptive.get_difficulty(state, t)
        print(f"  {i:>2}. {t}  [{diff}]")
    print("   r. random       w. weakest")
    raw = input("> ").strip().lower()
    if raw in ("", "q"):
        return None
    if raw == "r":
        return random.choice(topics)
    if raw == "w":
        w = adaptive.weakest_topic(state, topics)
        if w is None:
            print("(no attempts yet — picking random)")
            return random.choice(topics)
        return w
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(topics):
            return topics[idx]
    except ValueError:
        pass
    print("Didn't understand that. Try a number 1-10, r, or w.")
    return None


def _topic_context(index, topic: str) -> str:
    chunks = index.chunks_for_topic(topic)
    return "\n\n".join(c.raw for c in chunks)


def cmd_quiz_mcq(index, topics, state) -> None:
    topic = _pick_topic(topics, state)
    if topic is None:
        return
    difficulty = adaptive.get_difficulty(state, topic)
    print(f"\nGenerating 5 {difficulty} questions on '{topic}'...")
    context = _topic_context(index, topic)
    try:
        questions = llm.generate_mcq(context=context, topic=topic, difficulty=difficulty, n=5)
    except Exception as e:
        print(f"Error generating questions: {e}")
        return

    score = 0
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q.question}")
        for letter in ("A", "B", "C", "D"):
            print(f"  {letter}) {q.options[letter]}")
        ans = input("Your answer (A/B/C/D): ").strip().upper()[:1]
        correct = ans == q.correct
        if correct:
            print("Correct!")
            score += 1
        else:
            print(f"Wrong. Correct answer: {q.correct}) {q.options[q.correct]}")
        adaptive.record(state, topic, correct)

    adaptive.recompute_difficulty(state, topic)
    adaptive.save(state)
    print(f"\nYou scored {score}/{len(questions)}.")
    print(f"Topic '{topic}' difficulty is now: {adaptive.get_difficulty(state, topic)}")


def cmd_quiz_open(index, topics, state) -> None:
    topic = _pick_topic(topics, state)
    if topic is None:
        return
    difficulty = adaptive.get_difficulty(state, topic)
    print(f"\nGenerating 3 {difficulty} open-ended questions on '{topic}'...")
    context = _topic_context(index, topic)
    try:
        questions = llm.generate_open(context=context, topic=topic, difficulty=difficulty, n=3)
    except Exception as e:
        print(f"Error generating questions: {e}")
        return

    total = 0
    results = []
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q.question}")
        ans = input("Your answer: ").strip()
        try:
            grade = llm.grade_open(question=q.question, student_answer=ans, source=q.source)
        except Exception as e:
            print(f"  (grading failed: {e})")
            continue
        total += grade.score
        results.append((q, ans, grade))
        adaptive.record(state, topic, grade.score >= 7)

    adaptive.recompute_difficulty(state, topic)
    adaptive.save(state)

    print("\n" + "=" * 60)
    for i, (q, ans, grade) in enumerate(results, 1):
        print(f"\nQ{i}. {q.question}")
        print(f"  Score:    {grade.score}/10")
        print(f"  Feedback: {grade.feedback}")
        print(f"  Source:   {grade.source[:200]}{'...' if len(grade.source) > 200 else ''}")
    print("\n" + "=" * 60)
    print(f"Total: {total}/{3 * 10}")
    print(f"Topic '{topic}' difficulty is now: {adaptive.get_difficulty(state, topic)}")


def cmd_stats(topics, state) -> None:
    print()
    print(adaptive.stats_table(state, topics))


def cmd_plan(topics, state, debug: bool = False) -> None:
    print("\nBuilding study plan (the LLM will call tools to fetch your data)...")
    schemas = tools_plan.tool_schemas()
    dispatch = tools_plan.make_dispatch(state, topics)
    try:
        plan_text = llm.run_plan_tool_loop(schemas, dispatch, debug=debug)
    except Exception as e:
        print(f"Error: {e}")
        return

    invalid = tools_plan.hallucination_check(plan_text, topics)
    if invalid:
        print(f"\n[WARNING] Plan referenced topics not in your notes: {', '.join(invalid)}")
        print("These suggestions are ungrounded — ignore them or verify against your notes.\n")
    print("\n" + plan_text)


def main() -> int:
    p = argparse.ArgumentParser(prog="quizforge")
    p.add_argument("--notes", required=True, help="Path to the notes file")
    p.add_argument("--debug", action="store_true", help="Verbose tool-call logging for /plan")
    args = p.parse_args()

    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY missing. Copy .env.example to .env and paste your key.")
        return 1

    notes_path = Path(args.notes)
    if not notes_path.exists():
        print(f"ERROR: notes file not found: {notes_path}")
        return 1

    notes_text = notes_path.read_text(encoding="utf-8", errors="replace")
    sections = parse_sections(notes_text)
    topics = topic_titles(sections)
    print(f"Loaded {len(topics)} topics from {notes_path.name}.")

    chunks = chunk_sections(sections)
    print(f"Chunking notes into {len(chunks)} paragraphs and embedding (one moment)...")
    index = build_index(chunks)
    print("Ready.")

    state = adaptive.load(topics)

    print(BANNER)
    while True:
        try:
            line = input("\nquizforge> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print(HELP)
        elif line == "/quiz":
            cmd_quiz_mcq(index, topics, state)
        elif line in ("/quiz open", "/open"):
            cmd_quiz_open(index, topics, state)
        elif line == "/stats":
            cmd_stats(topics, state)
        elif line == "/plan":
            cmd_plan(topics, state, debug=args.debug)
        else:
            print("Unknown command. Try /help.")

    print("Goodbye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
