from __future__ import annotations

import re
import unicodedata
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
WORD_FILES = {
    "fr": BASE_DIR / "words_fr.txt",
    "en": BASE_DIR / "words.txt",
}
PHRASE_STARTS = {
    "fr": ("Bonjour", "Merci", "Je"),
    "en": ("Hello", "Thank you", "I"),
}
TOKEN = re.compile(r"\S+")


def normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(value))
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return stripped.casefold()


def load_words(language: str = "fr", words_path: str | Path | None = None) -> tuple[str, ...]:
    path = Path(words_path) if words_path is not None else WORD_FILES.get(language, WORD_FILES["fr"])
    try:
        lines = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    except OSError:
        return PHRASE_STARTS.get(language, PHRASE_STARTS["fr"])
    return tuple(lines)


def last_token(text: str) -> str:
    tokens = TOKEN.findall(str(text))
    return tokens[-1] if tokens else ""


def suggest_words(
    text: str, limit: int = 3, language: str = "fr", words_path: str | Path | None = None
) -> tuple[str, ...]:
    count = max(0, int(limit))
    if count == 0:
        return ()
    starts = PHRASE_STARTS.get(language, PHRASE_STARTS["fr"])
    prefix = normalize(last_token(text))
    if not prefix:
        return starts[:count]

    seen: set[str] = set()
    matches: list[str] = []
    for word in load_words(language, words_path):
        key = normalize(word)
        if key in seen:
            continue
        if key.startswith(prefix):
            seen.add(key)
            matches.append(word)
    return tuple((matches or list(starts))[:count])


def replace_partial(text: str, suggestion: str) -> str:
    source = str(text)
    replacement = str(suggestion)
    if not source or source[-1].isspace():
        return source + replacement + " "
    tokens = list(TOKEN.finditer(source))
    if not tokens:
        return replacement + " "
    return source[:tokens[-1].start()] + replacement + " "
