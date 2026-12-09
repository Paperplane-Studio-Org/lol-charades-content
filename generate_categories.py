"""Candidate content generation module using Google GenAI (Gemini)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import config
from content_rules import (
    ALLOWED_DIFFICULTIES,
    ALLOWED_ICONS,
    APPROVED_NEW_THEMES,
    CONTENT_DIRECTION,
    TARGET_MAX_SIZE,
    TARGET_MIN_SIZE,
)
from content_similarity import canonical_key, fuzzy_similarity


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _find_related_prompts(
    target_title: str,
    target_id: str,
    existing_categories: list[dict[str, Any]],
    limit: int = 80,
) -> list[str]:
    """Collect prompts from related categories to prevent cross-category duplicates."""
    related: list[str] = []
    for cat in existing_categories:
        if cat["id"] == target_id:
            continue
        if fuzzy_similarity(target_title, cat.get("title", "")) >= 45:
            related.extend(cat.get("words", [])[:25])
        if len(related) >= limit:
            break
    return related[:limit]


def build_category_generation_prompt(
    target_category: dict[str, Any],
    existing_categories: list[dict[str, Any]],
    needed_count: int,
) -> str:
    """Build a context-aware Gemini prompt for a single target category."""
    cat_id = target_category["id"]
    title = target_category["title"]
    description = target_category.get("description", "")
    existing_words = target_category.get("words", [])
    related_words = _find_related_prompts(title, cat_id, existing_categories)

    existing_inventory_summary = "\n".join(
        f"- {c['id']}: {c['title']} ({c.get('description', '')})"
        for c in existing_categories
    )

    return f"""
You are generating charades prompts for a specific category in LOL Charades.

Target Category:
- ID: {cat_id}
- Title: {title}
- Description: {description}
- Difficulty: {target_category.get('difficulty', 'medium')}
- Needed new prompts: {needed_count}

Content Direction:
{CONTENT_DIRECTION}

Playability & Quality Requirements:
- Every prompt must be actable through gestures/body movements or be a widely recognizable reference.
- Prefer 1-4 words per prompt (no long sentences, no abstract single words like "Action", "Scene", "Victory").
- Regional-language phrases (Hindi/Tamil/Telugu) are allowed ONLY as full, recognizable romanized catchphrases.
- Do NOT repeat any existing prompt or spelling/plural variant.
- Do NOT generate prompts that belong primarily to a different existing category.

Existing Prompts in '{cat_id}':
{json.dumps(existing_words[:120], ensure_ascii=False)}

Prompts in Related Categories (avoid duplicating these):
{json.dumps(related_words, ensure_ascii=False)}

Full Existing Category Inventory (do not overlap):
{existing_inventory_summary}

Return ONLY a valid JSON object matching this exact schema:
{{
  "id": "{cat_id}",
  "title": "{title}",
  "description": "{description}",
  "icon": "{target_category.get('icon', 'star')}",
  "color": "{target_category.get('color', '0xFF2196F3')}",
  "difficulty": "{target_category.get('difficulty', 'medium')}",
  "isLocked": {json.dumps(bool(target_category.get('isLocked', False)))},
  "tag": {json.dumps(target_category.get('tag'))},
  "words": ["Prompt 1", "Prompt 2"]
}}
""".strip()


def request_category_candidates(
    client: Any,
    model: str,
    target_category: dict[str, Any],
    existing_categories: list[dict[str, Any]],
    needed_count: int,
) -> dict[str, Any] | None:
    """Call Gemini for a single category and return parsed candidate dict."""
    prompt = build_category_generation_prompt(
        target_category, existing_categories, needed_count
    )
    response = client.models.generate_content(model=model, contents=prompt)
    cleaned = _strip_json_fences(response.text or "")
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("words"), list):
        raise ValueError(f"Invalid candidate payload for category '{target_category['id']}'.")

    # Filter out obvious exact canonical duplicates against existing words immediately
    existing_keys = {canonical_key(w) for w in target_category.get("words", [])}
    filtered_words = []
    for w in parsed["words"]:
        if isinstance(w, str) and w.strip() and canonical_key(w) not in existing_keys:
            filtered_words.append(w.strip())

    parsed["id"] = target_category["id"]
    parsed["title"] = target_category["title"]
    parsed["description"] = target_category.get("description", parsed.get("description", ""))
    parsed["icon"] = (
        target_category.get("icon")
        if target_category.get("icon") in ALLOWED_ICONS
        else "star"
    )
    parsed["color"] = target_category.get("color", "0xFF2196F3")
    diff = str(target_category.get("difficulty", "medium")).lower()
    parsed["difficulty"] = diff if diff in ALLOWED_DIFFICULTIES else "medium"
    parsed["isLocked"] = bool(target_category.get("isLocked", False))
    parsed["words"] = filtered_words
    return parsed


def generate_new_candidates(
    existing_categories: list[dict[str, Any]],
    client: Any,
    model: str,
    max_categories: int = 5,
) -> list[dict[str, Any]]:
    """Generate candidate prompts for under-sized existing categories and approved new themes."""
    candidates: list[dict[str, Any]] = []
    existing_by_id = {c["id"]: c for c in existing_categories}

    # 1. Top up existing categories below TARGET_MIN_SIZE
    under_sized = [
        c for c in existing_categories if len(c.get("words", [])) < TARGET_MIN_SIZE
    ]
    for cat in under_sized[:max_categories]:
        needed = min(TARGET_MAX_SIZE - len(cat.get("words", [])), 30)
        if needed <= 0:
            continue
        print(f"Generating {needed} candidate prompts for '{cat['id']}'...")
        cand = request_category_candidates(client, model, cat, existing_categories, needed)
        if cand and cand["words"]:
            candidates.append(cand)

    # 2. Generate approved non-overlapping new themes if slots remain
    remaining_slots = max_categories - len(candidates)
    if remaining_slots > 0:
        for theme in APPROVED_NEW_THEMES:
            if remaining_slots <= 0:
                break
            if theme["id"] in existing_by_id:
                continue
            if any(
                fuzzy_similarity(theme["title"], c.get("title", "")) >= 75
                for c in existing_categories
            ):
                continue
            print(f"Generating new approved category '{theme['id']}'...")
            target = dict(theme)
            target["words"] = []
            cand = request_category_candidates(
                client, model, target, existing_categories, TARGET_MIN_SIZE
            )
            if cand and cand["words"]:
                candidates.append(cand)
                remaining_slots -= 1

    return candidates


def regenerate_single_category(
    category_id: str,
    existing_categories: list[dict[str, Any]],
    client: Any,
    model: str,
) -> list[dict[str, Any]]:
    """Generate replacement candidates for a single existing category."""
    target = next((c for c in existing_categories if c["id"] == category_id), None)
    if target is None:
        raise ValueError(f"Category ID '{category_id}' not found in category.json.")

    needed = max(TARGET_MIN_SIZE - len(target.get("words", [])), 25)
    print(f"Regenerating {needed} candidate prompts for '{category_id}'...")
    cand = request_category_candidates(client, model, target, existing_categories, needed)
    return [cand] if cand and cand["words"] else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate candidate charades content via Gemini without modifying category.json."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate-new",
        action="store_true",
        help="Generate candidates for under-sized approved categories and new themes.",
    )
    group.add_argument(
        "--regenerate-category",
        metavar="CATEGORY_ID",
        help="Generate replacement candidates for a specific category ID.",
    )
    parser.add_argument("--input", type=Path, default=config.CATEGORY_FILE)
    parser.add_argument("--output", type=Path, default=config.GENERATED_CANDIDATES_FILE)
    parser.add_argument("--max-categories", type=int, default=5)
    args = parser.parse_args(argv)

    client = config.get_gemini_client()
    if client is None:
        print(
            "Error: GOOGLE_API_KEY not found or google-genai not available. "
            "Set GOOGLE_API_KEY in .env or environment.",
            file=sys.stderr,
        )
        return 1

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            existing_categories = json.load(f)
    except Exception as exc:
        print(f"Error loading {args.input}: {exc}", file=sys.stderr)
        return 1

    model = config.get_gemini_model()

    try:
        if args.generate_new:
            candidates = generate_new_candidates(
                existing_categories,
                client=client,
                model=model,
                max_categories=args.max_categories,
            )
        else:
            candidates = regenerate_single_category(
                args.regenerate_category,
                existing_categories,
                client=client,
                model=model,
            )
    except Exception as exc:
        print(f"Generation error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(
        f"Saved {len(candidates)} candidate category entries to {args.output}. "
        "Run 'python validate_categories.py --merge-generated' to validate and merge."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
