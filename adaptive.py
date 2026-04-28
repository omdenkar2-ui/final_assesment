"""Per-topic performance tracking with adaptive difficulty + persistence to performance.json."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path

PERF_PATH = Path("performance.json")
WINDOW = 5
LEVELS = ["easy", "medium", "hard"]


def _empty(topics: list[str]) -> dict:
    return {t: {"attempts": [], "difficulty": "medium"} for t in topics}


def load(topics: list[str]) -> dict:
    if not PERF_PATH.exists():
        return _empty(topics)
    try:
        data = json.loads(PERF_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _empty(topics)
    for t in topics:
        if t not in data:
            data[t] = {"attempts": [], "difficulty": "medium"}
        data[t].setdefault("attempts", [])
        data[t].setdefault("difficulty", "medium")
    return data


def save(state: dict) -> None:
    PERF_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def record(state: dict, topic: str, correct: bool) -> None:
    if topic not in state:
        state[topic] = {"attempts": [], "difficulty": "medium"}
    state[topic]["attempts"].append(bool(correct))


def recompute_difficulty(state: dict, topic: str) -> str:
    if topic not in state:
        return "medium"
    attempts = state[topic]["attempts"]
    window = attempts[-WINDOW:]
    if not window:
        return state[topic]["difficulty"]
    avg = sum(window) / len(window)
    cur = state[topic]["difficulty"]
    idx = LEVELS.index(cur)
    if avg > 0.7 and idx < 2:
        idx += 1
    elif avg < 0.4 and idx > 0:
        idx -= 1
    state[topic]["difficulty"] = LEVELS[idx]
    return LEVELS[idx]


def get_difficulty(state: dict, topic: str) -> str:
    return state.get(topic, {}).get("difficulty", "medium")


def overall_avg(state: dict, topic: str) -> float:
    a = state.get(topic, {}).get("attempts", [])
    return sum(a) / len(a) if a else 0.0


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound at 95% confidence. Returns 0.0 for n=0."""
    if n == 0:
        return 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (centre - margin) / denom)


def stats_table(state: dict, topics: list[str]) -> str:
    rows = [("Topic", "Attempts", "Avg", "Difficulty")]
    for t in topics:
        a = state.get(t, {}).get("attempts", [])
        avg = f"{sum(a)/len(a):.0%}" if a else "—"
        rows.append((t, str(len(a)), avg, state.get(t, {}).get("difficulty", "medium")))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    out = []
    for i, r in enumerate(rows):
        line = "  ".join(r[j].ljust(widths[j]) for j in range(4))
        out.append(line)
        if i == 0:
            out.append("  ".join("-" * widths[j] for j in range(4)))
    return "\n".join(out)


def weakest_topic(state: dict, topics: list[str], min_attempts: int = 1) -> str | None:
    candidates = [(t, sum(state[t]["attempts"]) / len(state[t]["attempts"]))
                  for t in topics
                  if state.get(t, {}).get("attempts") and len(state[t]["attempts"]) >= min_attempts]
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1])
    return candidates[0][0]
