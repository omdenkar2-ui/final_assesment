"""Parse the notes file into a fixed list of topics (numbered sections)."""
from __future__ import annotations
import re
from dataclasses import dataclass


SECTION_RE = re.compile(
    r"^(\d+)\.\s+(.+?)\n[-=]{3,}\s*\n",
    re.MULTILINE,
)


@dataclass
class Section:
    number: int
    title: str
    body: str


def parse_sections(notes_text: str) -> list[Section]:
    matches = list(SECTION_RE.finditer(notes_text))
    if not matches:
        raise ValueError("No numbered sections found in notes file.")
    sections: list[Section] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(notes_text)
        body = notes_text[start:end].strip()
        sections.append(Section(int(m.group(1)), m.group(2).strip(), body))
    return sections


def topic_titles(sections: list[Section]) -> list[str]:
    return [s.title for s in sections]
