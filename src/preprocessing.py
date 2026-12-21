"""Text preprocessing strategies P0–P4 with lemma caching."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from src.config import CACHE_DIR, NEGATION_MARKERS, PROTECTED_TOKENS, ensure_directories

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ]+(?:-[a-zA-Zа-яА-ЯёЁ]+)?|\d+|[\U0001F300-\U0001FAFF]|[^\w\s]", re.UNICODE)

# Minimal RU stop-words; negations and polarity intensifiers excluded.
BASE_STOPWORDS = frozenset(
    {
        "и",
        "в",
        "во",
        "на",
        "с",
        "со",
        "к",
        "ко",
        "о",
        "об",
        "обо",
        "от",
        "до",
        "для",
        "по",
        "из",
        "у",
        "за",
        "при",
        "про",
        "а",
        "но",
        "да",
        "или",
        "же",
        "ли",
        "бы",
        "то",
        "это",
        "этот",
        "эта",
        "эти",
        "тот",
        "та",
        "те",
        "как",
        "так",
        "там",
        "тут",
        "уже",
        "ещё",
        "еще",
        "был",
        "была",
        "были",
        "быть",
        "есть",
        "я",
        "мы",
        "вы",
        "он",
        "она",
        "они",
        "мне",
        "меня",
        "нас",
        "вам",
        "вас",
        "его",
        "её",
        "их",
        "что",
        "чтобы",
        "если",
        "когда",
        "чем",
        "также",
        "тоже",
    }
)


_morph = None
_lemma_disk_cache: dict[str, str] = {}
_lemma_cache_loaded = False


def _get_morph():
    global _morph
    if _morph is None:
        import pymorphy3

        _morph = pymorphy3.MorphAnalyzer()
    return _morph


def _lemma_cache_path() -> Path:
    ensure_directories()
    try:
        from src import runtime

        base = Path(runtime.get("lemma_cache"))
    except Exception:
        base = CACHE_DIR
    base.mkdir(parents=True, exist_ok=True)
    return base / "lemma_cache.json"


def _load_lemma_cache() -> None:
    global _lemma_cache_loaded, _lemma_disk_cache
    if _lemma_cache_loaded:
        return
    path = _lemma_cache_path()
    if path.exists():
        try:
            _lemma_disk_cache = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            _lemma_disk_cache = {}
    _lemma_cache_loaded = True


def save_lemma_cache() -> None:
    ensure_directories()
    path = _lemma_cache_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_lemma_disk_cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=200_000)
def lemmatize_token(token: str) -> str:
    _load_lemma_cache()
    key = token.lower()
    if key in _lemma_disk_cache:
        return _lemma_disk_cache[key]
    morph = _get_morph()
    lemma = morph.parse(key)[0].normal_form
    _lemma_disk_cache[key] = lemma
    return lemma


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def preprocess_p0(text: str) -> str:
    """Minimal: strip, normalize whitespace, keep structure."""
    if text is None:
        return ""
    t = str(text).replace("\x00", " ").strip()
    return WS_RE.sub(" ", t)


def preprocess_p1(text: str) -> str:
    """Basic normalization: lower, unicode NFKC, URL placeholder, tokenize join."""
    t = preprocess_p0(text)
    t = unicodedata.normalize("NFKC", t).lower()
    t = URL_RE.sub(" <URL> ", t)
    tokens = tokenize(t)
    return " ".join(tokens)


def preprocess_p2(text: str) -> str:
    """P1 + lemmatization."""
    t = preprocess_p1(text)
    tokens = []
    for tok in t.split():
        if re.fullmatch(r"[a-zа-яё]+(?:-[a-zа-яё]+)?", tok, re.IGNORECASE):
            tokens.append(lemmatize_token(tok))
        else:
            tokens.append(tok)
    return " ".join(tokens)


def preprocess_p3(text: str) -> str:
    """P2 + stop-word removal (negations preserved)."""
    t = preprocess_p2(text)
    tokens = []
    for tok in t.split():
        if tok in PROTECTED_TOKENS or tok in NEGATION_MARKERS:
            tokens.append(tok)
            continue
        if tok in BASE_STOPWORDS:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def preprocess_p4(text: str) -> str:
    """
    Controlled negation marking: attach NOT_ to the next content token after negation.
    Preserves negation signal for bag-of-words models.
    """
    t = preprocess_p2(text)
    tokens = t.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in NEGATION_MARKERS and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            # Skip punctuation-only next tokens
            if re.search(r"[a-zа-яё0-9]", nxt, re.IGNORECASE):
                out.append(tok)
                out.append(f"NOT_{nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    # Optional light stop-word removal like P3 but keep NOT_ forms
    filtered = []
    for tok in out:
        base = tok[4:] if tok.startswith("NOT_") else tok
        if tok.startswith("NOT_") or tok in PROTECTED_TOKENS or tok in NEGATION_MARKERS:
            filtered.append(tok)
            continue
        if base in BASE_STOPWORDS:
            continue
        filtered.append(tok)
    return " ".join(filtered)


PREPROCESSORS = {
    "P0": preprocess_p0,
    "P1": preprocess_p1,
    "P2": preprocess_p2,
    "P3": preprocess_p3,
    "P4": preprocess_p4,
}


def apply_preprocessing(
    texts: Iterable[str],
    variant: str,
    *,
    persist_lemma_cache: bool = True,
) -> list[str]:
    if variant not in PREPROCESSORS:
        raise ValueError(f"Unknown preprocessing variant: {variant}")
    fn = PREPROCESSORS[variant]
    result = [fn(t) for t in texts]
    if persist_lemma_cache and variant in {"P2", "P3", "P4"}:
        save_lemma_cache()
    return result


def preprocessing_examples(text: str) -> dict[str, str]:
    return {name: fn(text) for name, fn in PREPROCESSORS.items()}


def cache_key_for_texts(texts: list[str], variant: str) -> str:
    h = hashlib.sha256()
    h.update(variant.encode())
    for t in texts:
        h.update(b"\0")
        h.update(t.encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]
