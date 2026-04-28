# DECISIONS.md

QuizForge ships with a project-local `.env` for the Anthropic API key — `load_dotenv()` reads it from the project root, no external project directories or absolute paths are referenced anywhere in the Python source.

---

## Section 1 — Chunk Size (Milestone 1)

QuizForge chunks the notes by paragraph within each numbered section, prefixing every chunk with `[Topic: <section title>]`. On `ml_basics.txt`, this yields 62 chunks averaging 233 characters (max 353), comfortably under the 256-token cap of `all-MiniLM-L6-v2`. Paragraph boundaries are already semantic — the author chose them — so respecting them keeps each chunk a coherent idea instead of a sentence fragment.

If chunks were one sentence each, single facts get severed from the qualifying clause that gives them meaning ("Cross-Entropy Loss is used for classification" without the next sentence loses the why), and retrieval starts surfacing fragments that read like trivia rather than understanding. If a chunk were the whole file, embeddings collapse to a single average direction and the retriever can't distinguish "Supervised Learning" from "Loss Functions" — every query would return the same blob, defeating the whole point of RAG. The topic-prefix is a small but real lift: when the body text overlaps across sections (overfitting is mentioned in Supervised, Decision Trees, and Neural Networks) the prefix anchors the embedding to the right section.

---

## Section 2 — Open-Answer Grading Prompt (Milestone 2)

Below is the actual grading prompt shipped in `llm.py::GRADE_SYSTEM`:

```
You are a fair grader of short-answer quiz responses.
Compare the STUDENT_ANSWER to the SOURCE_PASSAGE for the QUESTION.
Award full credit when the student expresses the same idea in their own words,
even if they use entirely different terminology than the source.
Evaluate semantic equivalence, not surface phrasing or keyword overlap.
Only deduct points for missing concepts, factually wrong claims, or off-topic content.
Score 0-10: 10 = fully correct in any phrasing; 7-9 = mostly correct, minor gaps;
4-6 = partially correct; 1-3 = mostly wrong but related;
0 = blank, off-topic, or contradicts the source.
Return ONLY a JSON object wrapped in <json>...</json> tags:
{"score": int 0-10, "feedback": str (one sentence: what was right, what was missing, what was wrong)}.
```

The load-bearing instruction is **"Evaluate semantic equivalence, not surface phrasing or keyword overlap."** That single sentence is what makes the rubric example work: if the source says *"Supervised learning uses labeled data to train models"* and the student writes *"In supervised learning, the training data has known outputs that the model learns to predict,"* the words `labeled data` never appear in the answer — but the *idea* is identical. A grader without that instruction tends to anchor on lexical overlap, marking the paraphrase down because the surface words diverge. Removing the line would silently regress every paraphrased correct answer to a partial-credit score, which would teach the student that QuizForge wants regurgitation and would make `/stats` register false-weakness on topics they actually understand. The reinforcing line "Award full credit when the student expresses the same idea in their own words, even if they use entirely different terminology than the source" exists for the same reason — keyword-graders are the default failure mode of LLM-as-judge, so the prompt explicitly forbids it twice.

---

## Section 3 — Difficulty Encoding (Milestone 3)

Difficulty is injected into MCQ and open-question generation via this fragment in `llm.py`:

```
DIFFICULTY_GUIDE = {
    "easy":   "EASY = recall and definitions. Ask the student to state, name, or define a concept directly stated in the source.",
    "medium": "MEDIUM = understanding and comparison. Ask the student to explain how concepts differ, why something works, or to interpret the source.",
    "hard":   "HARD = application and analysis. Give a short scenario or example and ask the student to apply the source ideas to it, or analyze tradeoffs.",
}
```

The chosen level for the topic is interpolated into the system prompt (`f"Difficulty: {DIFFICULTY_GUIDE[difficulty]}\n"`), so the model sees a concrete behavioral spec rather than just the word "easy." The current code does **not** verify post-hoc that the model honored the request — if the LLM produces a hard scenario question when "easy" was asked, the user just gets it. A concrete fix: after parsing the JSON, run each generated question stem through a lightweight classifier — either a regex rule (questions starting with `What is`, `Define`, `Name` → easy; `How does ... differ`, `Why` → medium; `A company has ...`, `Suppose` → hard) or a follow-up Anthropic call asking it to label the questions against the same rubric. If ≥40% of the batch is misclassified relative to the requested level, regenerate once with a stronger system message ("STRICT: every question must match the EASY/MEDIUM/HARD rubric — do not produce harder questions than asked"). Either approach is a code-level guard, not just a prompt tweak.

---

## Section 4 — Study Plan (Milestone 4)

### Question A — Hallucination defense

After the tool-calling loop produces a plan, `tools_plan.hallucination_check` parses every line of the form `^\d+\.\s*<Topic>:` and matches each extracted topic against the canonical list returned by `get_notes_outline()`. Matching is case-insensitive and tolerates minor paraphrasing via substring matching either direction (so "Bias and Fairness" matches "Bias and Fairness in ML" and vice versa). Any topic that doesn't match any valid topic is collected into an `invalid` list, and `cmd_plan` prints a `[WARNING] Plan referenced topics not in your notes: ...` banner above the plan before showing it. The user sees both the plan and the warning, so they can decide whether to trust it — the system never silently passes hallucinations through. A pure prompt fix can't guarantee the model never drifts, but the post-hoc check is deterministic: if the plan suggests "Reinforcement Learning" against this notes file, the warning fires every time.

### Question B — Low-data trustworthiness

If a student has answered 2 questions total and got 1 wrong, naive averaging on a per-topic basis can make a topic look like a 0% crisis when really we just don't have enough data to say anything. `get_weak_topics(threshold)` enforces two layered defenses: a topic is only eligible to be flagged "weak" if `attempts >= 3`; topics below that threshold go into a separate `unproven` bucket. The system prompt instructs the LLM that unproven topics should be scheduled for **assessment**, not flagged as weak areas needing remediation. Reported scores use the Wilson 95% lower bound rather than the raw average, so 1/1 correct returns a lower bound around 0.21 (not 1.0) and 0/1 correct returns 0.0 with a wide implicit interval — single answers can no longer dominate the planner's view. Together these mean a 2-attempt student gets a plan focused on baseline assessment across all topics, not a confidently-wrong list of "weak areas" derived from two coin flips.
