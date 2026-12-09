"""Text normalization, fuzzy matching, and batched semantic similarity utilities."""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from content_rules import (
    NEAR_DUPLICATE_THRESHOLD,
    SEMANTIC_REVIEW_LOW_THRESHOLD,
)

try:
    from rapidfuzz import fuzz as _rapidfuzz_fuzz
except ImportError:  # pragma: no cover
    _rapidfuzz_fuzz = None


_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "its", "and", "or"}


def normalize_whitespace(text: str) -> str:
    """Trim leading/trailing whitespace and collapse internal whitespace."""
    return _WHITESPACE_RE.sub(" ", text.strip())


def normalize_punctuation(text: str) -> str:
    """Remove punctuation while preserving alphanumeric tokens and spaces."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("&", " and ")
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return normalize_whitespace(cleaned)


def _singularize_token(token: str) -> str:
    """Conservatively singularize a lowercase token without mangling short/irregular words."""
    if len(token) >= 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if (
        len(token) >= 4
        and token.endswith("s")
        and not token.endswith(("ss", "us", "is", "as", "os"))
    ):
        return token[:-1]
    return token


def _normalize_spelling_token(token: str) -> str:
    """Normalize common doubled-vowel transliteration variants (e.g., Andaaz -> Andaz)."""
    t = re.sub(r"aa+", "a", token)
    t = re.sub(r"ee+", "i", t)
    t = re.sub(r"oo+", "u", t)
    return t


def normalize_tokens(text: str, *, apply_spelling_variants: bool = True) -> list[str]:
    """Return normalized tokens for canonical comparison."""
    cleaned = normalize_punctuation(text).lower()
    tokens = []
    for raw_tok in cleaned.split():
        tok = _singularize_token(raw_tok)
        if apply_spelling_variants:
            tok = _normalize_spelling_token(tok)
        if tok:
            tokens.append(tok)
    return tokens


def canonical_key(text: str) -> str:
    """Return a canonical key for exact/variant duplicate detection."""
    return " ".join(normalize_tokens(text, apply_spelling_variants=True))


def fuzzy_similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity score (0-100) between two prompts."""
    norm_a = normalize_punctuation(a).lower()
    norm_b = normalize_punctuation(b).lower()
    if not norm_a or not norm_b:
        return 0.0
    if _rapidfuzz_fuzz is not None:
        ratio = _rapidfuzz_fuzz.ratio(norm_a, norm_b)
        token_sort = _rapidfuzz_fuzz.token_sort_ratio(norm_a, norm_b)
        return float(max(ratio, token_sort))
    return round(SequenceMatcher(None, norm_a, norm_b).ratio() * 100.0, 2)


def token_jaccard(a: str, b: str) -> float:
    """Compute Jaccard similarity of normalized content tokens (0.0-1.0)."""
    ta = set(normalize_tokens(a)) - _STOPWORDS
    tb = set(normalize_tokens(b)) - _STOPWORDS
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_distinct_subject_action(a: str, b: str) -> bool:
    """Return True if two prompts share a subject/verb but represent distinct acting experiences.

    Examples:
    - 'Elephant' vs 'Elephant Trumpeting' (bare noun vs specific action)
    - 'Monkey' vs 'Monkey Swinging'
    - 'Dog Wagging Tail' vs 'Dog Chasing Its Tail' (different action)
    - 'Watching Movie' vs 'Watching TV' (different object)
    """
    ta = [t for t in normalize_tokens(a, apply_spelling_variants=False) if t not in _STOPWORDS]
    tb = [t for t in normalize_tokens(b, apply_spelling_variants=False) if t not in _STOPWORDS]
    if not ta or not tb:
        return False
    if ta == tb:
        return False

    set_a, set_b = set(ta), set(tb)

    # Case 1: One is a subset of the other with an added action/gerund or meaningful modifier
    # e.g., "Elephant" vs "Elephant Trumpeting"
    if set_a < set_b or set_b < set_a:
        diff = (set_b - set_a) if set_a < set_b else (set_a - set_b)
        # If the extra tokens include a gerund (-ing) or distinct noun/verb, keep both
        if any(tok.endswith("ing") for tok in diff):
            return True
        if len(min(ta, tb, key=len)) == 1 and len(diff) >= 1:
            return True

    # Case 2: Overlapping subject/verb, but genuinely different non-stopword concepts
    # e.g., "Dog Wagging Tail" vs "Dog Chasing Its Tail", "Watching Movie" vs "Watching TV".
    # Do NOT treat minor typos ("Brushing" vs "Brushng") or morphological variants
    # ("Celebrating" vs "Celebration") as distinct.
    common = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a
    if common and only_a and only_b:
        canon_only_a = {_normalize_spelling_token(t) for t in only_a}
        canon_only_b = {_normalize_spelling_token(t) for t in only_b}
        if canon_only_a != canon_only_b:
            diff_sim = fuzzy_similarity(
                " ".join(sorted(only_a)), " ".join(sorted(only_b))
            )
            if diff_sim < 68.0:
                return True

    return False


def classify_pair_deterministic(a: str, b: str) -> tuple[str, float]:
    """Classify a pair of prompts deterministically.

    Returns (label, score) where label is one of:
    - 'EXACT'
    - 'NEAR_DUPLICATE'
    - 'AMBIGUOUS'
    - 'DISTINCT'
    - 'DIFFERENT'
    """
    if canonical_key(a) == canonical_key(b):
        return ("EXACT", 100.0)

    score = fuzzy_similarity(a, b)
    if is_distinct_subject_action(a, b):
        return ("DISTINCT", score)

    if score >= NEAR_DUPLICATE_THRESHOLD:
        return ("NEAR_DUPLICATE", score)
    if score >= SEMANTIC_REVIEW_LOW_THRESHOLD:
        return ("AMBIGUOUS", score)
    return ("DIFFERENT", score)


def classify_semantic_pairs_batch(
    pairs: list[tuple[str, str]],
    client: Any | None = None,
    model: str = "gemini-3.1-flash-lite",
    batch_size: int = 25,
) -> list[dict[str, Any]]:
    """Classify ambiguous prompt pairs in batches using Gemini if available.

    When client is None or an API call fails, falls back safely to
    'RELATED_BUT_DISTINCT' with flagged=True so uncertain content is preserved.
    """
    results: list[dict[str, Any]] = []
    if not pairs:
        return results

    if client is None:
        for a, b in pairs:
            results.append(
                {
                    "prompt_a": a,
                    "prompt_b": b,
                    "classification": "RELATED_BUT_DISTINCT",
                    "confidence": 0.5,
                    "reason": "Offline mode: ambiguous pair retained and flagged for review.",
                    "flagged": True,
                }
            )
        return results

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        numbered = "\n".join(
            f'{idx}. "{a}" vs "{b}"' for idx, (a, b) in enumerate(batch)
        )
        prompt = (
            "You are auditing a charades game word list.\n"
            "Classify each pair as one of:\n"
            "- DUPLICATE: exact same charades concept/acting prompt (e.g. 'Celebrating Victory' vs 'Victory Celebration', 'Running Fast' vs 'Sprinting').\n"
            "- RELATED_BUT_DISTINCT: same topic/subject, but distinct acting experience (e.g. 'Dog Wagging Tail' vs 'Dog Chasing Its Tail', 'Watching Movie' vs 'Watching TV').\n"
            "- DIFFERENT: unrelated concepts.\n\n"
            f"Pairs:\n{numbered}\n\n"
            "Return ONLY a JSON array of objects with keys: "
            "index (int), classification (string), confidence (float 0..1), reason (string)."
        )
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text = (response.text or "").strip()
            if text.startswith("```json"):
                text = text[7:]
            elif text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            parsed = json.loads(text.strip())
            by_idx = {
                int(item["index"]): item
                for item in parsed
                if isinstance(item, dict) and "index" in item
            }
            for idx, (a, b) in enumerate(batch):
                item = by_idx.get(idx)
                if item and item.get("classification") in {
                    "DUPLICATE",
                    "RELATED_BUT_DISTINCT",
                    "DIFFERENT",
                }:
                    conf = float(item.get("confidence", 0.75))
                    results.append(
                        {
                            "prompt_a": a,
                            "prompt_b": b,
                            "classification": item["classification"],
                            "confidence": conf,
                            "reason": str(item.get("reason", "")),
                            "flagged": conf < 0.85,
                        }
                    )
                else:
                    results.append(
                        {
                            "prompt_a": a,
                            "prompt_b": b,
                            "classification": "RELATED_BUT_DISTINCT",
                            "confidence": 0.5,
                            "reason": "Incomplete Gemini batch item; retained for review.",
                            "flagged": True,
                        }
                    )
        except Exception as exc:
            for a, b in batch:
                results.append(
                    {
                        "prompt_a": a,
                        "prompt_b": b,
                        "classification": "RELATED_BUT_DISTINCT",
                        "confidence": 0.5,
                        "reason": f"Gemini semantic check failed ({exc}); retained for review.",
                        "flagged": True,
                    }
                )

    return results
