"""Tool definitions and dispatch for the /plan tool-calling loop, plus the post-hoc hallucination check."""
from __future__ import annotations
import re
from adaptive import wilson_lower_bound

MIN_ATTEMPTS_FOR_WEAK = 3


def tool_schemas() -> list[dict]:
    return [
        {
            "name": "get_performance_summary",
            "description": (
                "Returns per-topic stats: number of attempts, average score 0-1, current difficulty level. "
                "Includes ALL topics, even ones with zero attempts."
            ),
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_weak_topics",
            "description": (
                "Returns topics where the Wilson 95% lower-bound score is below `threshold` AND "
                f"the student has attempted at least {MIN_ATTEMPTS_FOR_WEAK} questions on the topic. "
                "Topics with fewer attempts are returned separately as `unproven` and should be scheduled "
                "for assessment, not labeled weak."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "threshold": {"type": "number", "description": "Score threshold 0-1, e.g. 0.6"}
                },
                "required": ["threshold"],
            },
        },
        {
            "name": "get_notes_outline",
            "description": "Returns the canonical list of topic names from the user's loaded notes file.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
    ]


def make_dispatch(state: dict, topics: list[str]) -> dict:
    def get_performance_summary():
        out = []
        for t in topics:
            a = state.get(t, {}).get("attempts", [])
            avg = sum(a) / len(a) if a else 0.0
            out.append({
                "topic": t,
                "attempts": len(a),
                "avg_score": round(avg, 3),
                "wilson_lower_bound": round(wilson_lower_bound(sum(a), len(a)), 3),
                "difficulty": state.get(t, {}).get("difficulty", "medium"),
            })
        return {"topics": out}

    def get_weak_topics(threshold: float):
        weak = []
        unproven = []
        for t in topics:
            a = state.get(t, {}).get("attempts", [])
            n = len(a)
            if n < MIN_ATTEMPTS_FOR_WEAK:
                unproven.append({"topic": t, "attempts": n})
                continue
            wlb = wilson_lower_bound(sum(a), n)
            if wlb < threshold:
                weak.append({
                    "topic": t,
                    "attempts": n,
                    "avg_score": round(sum(a) / n, 3),
                    "wilson_lower_bound": round(wlb, 3),
                })
        weak.sort(key=lambda x: x["wilson_lower_bound"])
        return {"weak": weak, "unproven": unproven, "threshold": threshold}

    def get_notes_outline():
        return {"topics": list(topics)}

    return {
        "get_performance_summary": get_performance_summary,
        "get_weak_topics": get_weak_topics,
        "get_notes_outline": get_notes_outline,
    }


def hallucination_check(plan_text: str, valid_topics: list[str]) -> list[str]:
    """Return list of plan-suggested topics that don't match any valid topic."""
    suggested = []
    for line in plan_text.splitlines():
        m = re.match(r"^\s*\d+\.\s*([^:]+):", line)
        if m:
            suggested.append(m.group(1).strip())
    invalid = []
    valid_lower = [v.lower() for v in valid_topics]
    for s in suggested:
        sl = s.lower()
        match = any(sl == v or sl in v or v in sl for v in valid_lower)
        if not match:
            invalid.append(s)
    return invalid
