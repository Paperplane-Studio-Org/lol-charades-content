"""Content validation, deduplication, and curation module for LOL Charades."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import config
from content_report import PromptAuditEntry, ValidationReport
from content_rules import (
    ALLOWED_DIFFICULTIES,
    ALLOWED_ICONS,
    ALLOWED_PROMPT_PATTERN,
    CATEGORY_CONTENT_OVERLAP_THRESHOLD,
    CATEGORY_MERGE_FAMILIES,
    CATEGORY_PRIORITY_OVERRIDES,
    CATEGORY_TITLE_SIMILARITY_THRESHOLD,
    CLASS_ACTABLE,
    CLASS_INVALID,
    CLASS_RECOGNIZABLE_REFERENCE,
    CLASS_WEAK,
    DIALOGUE_CATEGORY_IDS,
    DIALOGUE_MAX_WORDS,
    GENERIC_DIALOGUE_REJECTS,
    MAX_PROMPT_LENGTH,
    MAX_PROMPT_WORDS,
    MIN_PROMPT_LENGTH,
    OFFENSIVE_TERMS,
    REQUIRED_CATEGORY_FIELDS,
    WEAK_REWRITE_MAP,
    WEAK_UNRECOVERABLE_TERMS,
)
from content_similarity import (
    canonical_key,
    classify_pair_deterministic,
    classify_semantic_pairs_batch,
    fuzzy_similarity,
    normalize_whitespace,
)


def calculate_font_color(hex_color_str: str) -> str:
    """Calculate whether black or white text should be used based on WCAG luminance."""
    try:
        cleaned = hex_color_str.strip()
        if cleaned.startswith("0x") or cleaned.startswith("0X"):
            cleaned = cleaned[2:]
        if cleaned.startswith("#"):
            cleaned = cleaned[1:]
        if len(cleaned) == 8:
            cleaned = cleaned[2:]
        if len(cleaned) != 6:
            return "0xFF000000"

        r_raw = int(cleaned[0:2], 16) / 255.0
        g_raw = int(cleaned[2:4], 16) / 255.0
        b_raw = int(cleaned[4:6], 16) / 255.0

        def adjust(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        luminance = (
            0.2126 * adjust(r_raw) + 0.7152 * adjust(g_raw) + 0.0722 * adjust(b_raw)
        )
        return "0xFF000000" if luminance > 0.15 else "0xFFFFFFFF"
    except Exception:
        return "0xFF000000"


def load_json_file(path: Path) -> Any:
    """Load and parse JSON from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_raw_category_schema(cat: Any, index: int) -> list[str]:
    """Validate a single category dict and return a list of schema error strings."""
    errors: list[str] = []
    if not isinstance(cat, dict):
        return [f"Category at index {index} is not a JSON object."]

    cat_id = cat.get("id", f"index_{index}")
    for field_name in REQUIRED_CATEGORY_FIELDS:
        if field_name not in cat:
            errors.append(f"Category '{cat_id}' missing required field '{field_name}'.")

    if not isinstance(cat.get("id"), str) or not cat["id"].strip():
        errors.append(f"Category at index {index} has invalid 'id'.")
    if not isinstance(cat.get("title"), str) or not cat["title"].strip():
        errors.append(f"Category '{cat_id}' has invalid 'title'.")
    if not isinstance(cat.get("description"), str) or not cat["description"].strip():
        errors.append(f"Category '{cat_id}' has invalid 'description'.")

    difficulty = str(cat.get("difficulty", "")).lower()
    if difficulty not in ALLOWED_DIFFICULTIES:
        errors.append(
            f"Category '{cat_id}' has invalid difficulty '{cat.get('difficulty')}'."
        )

    if not isinstance(cat.get("isLocked"), bool):
        errors.append(f"Category '{cat_id}' field 'isLocked' must be boolean.")

    words = cat.get("words")
    if not isinstance(words, list) or len(words) == 0:
        errors.append(f"Category '{cat_id}' must have a non-empty 'words' array.")
    elif not all(isinstance(w, str) for w in words):
        errors.append(f"Category '{cat_id}' contains non-string entries in 'words'.")

    return errors


def _word_overlap_ratio(words_a: list[str], words_b: list[str]) -> float:
    """Compute overlap coefficient between two word lists using canonical keys."""
    set_a = {canonical_key(w) for w in words_a if canonical_key(w)}
    set_b = {canonical_key(w) for w in words_b if canonical_key(w)}
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / min(len(set_a), len(set_b))


def _merge_similar_categories(
    categories: list[dict[str, Any]],
    report: ValidationReport,
) -> list[dict[str, Any]]:
    """Safely merge duplicate/overlapping categories while preserving survivor IDs."""
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for cat in categories:
        cid = cat["id"]
        if cid in by_id:
            # Exact same ID from generated_candidates or duplicate entry: merge words
            existing = by_id[cid]
            existing["words"] = list(existing["words"]) + list(cat["words"])
            report.categories_merged.append(
                {
                    "retired_id": cid,
                    "retired_title": cat["title"],
                    "survivor_id": cid,
                    "survivor_title": existing["title"],
                    "reason": "Merged matching category ID",
                }
            )
        else:
            copy_cat = dict(cat)
            copy_cat["words"] = list(cat["words"])
            by_id[cid] = copy_cat
            order.append(cid)

    retired_ids: set[str] = set()

    # 1. Curated merge families (verify thematic/content compatibility first)
    for survivor_id, candidate_ids in CATEGORY_MERGE_FAMILIES.items():
        if survivor_id not in by_id:
            continue
        survivor = by_id[survivor_id]
        for dup_id in candidate_ids:
            if dup_id not in by_id or dup_id in retired_ids or dup_id == survivor_id:
                continue
            dup = by_id[dup_id]
            title_sim = fuzzy_similarity(survivor["title"], dup["title"])
            overlap = _word_overlap_ratio(survivor["words"], dup["words"])
            if title_sim >= 55 or overlap >= 0.05:
                survivor["words"].extend(dup["words"])
                if not dup.get("isLocked", True):
                    survivor["isLocked"] = False
                retired_ids.add(dup_id)
                report.categories_merged.append(
                    {
                        "retired_id": dup_id,
                        "retired_title": dup["title"],
                        "survivor_id": survivor_id,
                        "survivor_title": survivor["title"],
                        "reason": (
                            f"Overlapping theme merged into survivor "
                            f"(title_sim={title_sim:.1f}, overlap={overlap:.2f})"
                        ),
                    }
                )

    # 2. Dynamic check for any remaining high-similarity + high-overlap categories
    active_ids = [cid for cid in order if cid not in retired_ids]
    for i, cid_a in enumerate(active_ids):
        if cid_a in retired_ids:
            continue
        cat_a = by_id[cid_a]
        for cid_b in active_ids[i + 1 :]:
            if cid_b in retired_ids:
                continue
            cat_b = by_id[cid_b]
            title_sim = fuzzy_similarity(cat_a["title"], cat_b["title"])
            overlap = _word_overlap_ratio(cat_a["words"], cat_b["words"])
            if (
                title_sim >= CATEGORY_TITLE_SIMILARITY_THRESHOLD
                and overlap >= CATEGORY_CONTENT_OVERLAP_THRESHOLD
            ):
                # Prefer unlocked category or higher-priority survivor
                prio_a = CATEGORY_PRIORITY_OVERRIDES.get(cid_a, 50)
                prio_b = CATEGORY_PRIORITY_OVERRIDES.get(cid_b, 50)
                if (not cat_b.get("isLocked", True) and cat_a.get("isLocked", True)) or (
                    prio_b < prio_a
                ):
                    survivor, dup = cat_b, cat_a
                    surv_id, dup_id = cid_b, cid_a
                else:
                    survivor, dup = cat_a, cat_b
                    surv_id, dup_id = cid_a, cid_b

                survivor["words"].extend(dup["words"])
                if not dup.get("isLocked", True):
                    survivor["isLocked"] = False
                retired_ids.add(dup_id)
                report.categories_merged.append(
                    {
                        "retired_id": dup_id,
                        "retired_title": dup["title"],
                        "survivor_id": surv_id,
                        "survivor_title": survivor["title"],
                        "reason": (
                            f"High title & content similarity "
                            f"(title_sim={title_sim:.1f}, overlap={overlap:.2f})"
                        ),
                    }
                )

    return [by_id[cid] for cid in order if cid not in retired_ids]


def validate_and_rewrite_prompt(
    raw_prompt: str,
    category_id: str,
) -> tuple[bool, str | None, str, str]:
    """Validate and optionally rewrite a single prompt.

    Returns (keep, final_text, classification, reason).
    """
    cleaned = normalize_whitespace(raw_prompt)
    if not cleaned:
        return (False, None, CLASS_INVALID, "Empty or whitespace-only prompt.")

    if len(cleaned) < MIN_PROMPT_LENGTH or len(cleaned) > MAX_PROMPT_LENGTH:
        return (
            False,
            None,
            CLASS_INVALID,
            f"Prompt length ({len(cleaned)}) outside allowed bounds ({MIN_PROMPT_LENGTH}-{MAX_PROMPT_LENGTH}).",
        )

    if not ALLOWED_PROMPT_PATTERN.match(cleaned):
        return (
            False,
            None,
            CLASS_INVALID,
            "Prompt contains non-English script or unsupported characters.",
        )

    lowered = cleaned.lower()
    tokens = set(re.findall(r"[a-z0-9]+", lowered))
    if tokens & OFFENSIVE_TERMS or any(term in lowered for term in OFFENSIVE_TERMS if " " in term):
        return (False, None, CLASS_INVALID, "Prompt contains offensive or explicit term.")

    word_count = len(cleaned.split())
    max_words = DIALOGUE_MAX_WORDS if category_id in DIALOGUE_CATEGORY_IDS else MAX_PROMPT_WORDS
    if word_count > max_words:
        return (
            False,
            None,
            CLASS_INVALID,
            f"Prompt exceeds maximum word count ({word_count} > {max_words}).",
        )

    # Check dialogue-specific rules
    if category_id in DIALOGUE_CATEGORY_IDS:
        bare = re.sub(r"[^\w\s]", "", lowered).strip()
        if bare in GENERIC_DIALOGUE_REJECTS or (word_count == 1 and bare in WEAK_UNRECOVERABLE_TERMS):
            return (
                False,
                None,
                CLASS_WEAK,
                "Single generic word or bare name is not a valid dialogue/catchphrase.",
            )

    # Check safe weak-prompt rewrites
    bare_lower = re.sub(r"[^\w\s]", "", lowered).strip()
    if bare_lower in WEAK_REWRITE_MAP:
        rewritten = WEAK_REWRITE_MAP[bare_lower]
        return (
            True,
            rewritten,
            CLASS_ACTABLE,
            f"Rewrote weak/vague prompt '{cleaned}' into specific playable phrase.",
        )

    if bare_lower in WEAK_UNRECOVERABLE_TERMS:
        return (
            False,
            None,
            CLASS_WEAK,
            "Prompt is too abstract/vague for charades and cannot be safely rewritten.",
        )

    classification = (
        CLASS_ACTABLE if word_count >= 2 else CLASS_RECOGNIZABLE_REFERENCE
    )
    return (True, cleaned, classification, "Valid prompt.")


def _choose_better_phrasing(a: str, b: str) -> str:
    """Choose the stronger formatting between two canonical duplicates."""
    # Prefer Title Case / mixed case over all-lowercase, and shorter cleaner punctuation
    score_a = (sum(1 for c in a if c.isupper()), -len(a))
    score_b = (sum(1 for c in b if c.isupper()), -len(b))
    return a if score_a >= score_b else b


def _deduplicate_within_category(
    words: list[str],
    category_id: str,
    report: ValidationReport,
    client: Any | None = None,
    model: str = "gemini-3.1-flash-lite",
) -> list[str]:
    """Deduplicate exact, near, and optional semantic duplicates within a category."""
    kept: list[str] = []
    kept_keys: dict[str, int] = {}
    ambiguous_pairs: list[tuple[int, int, str, str]] = []

    for word in words:
        key = canonical_key(word)
        if not key:
            continue

        # 1. Exact canonical duplicate
        if key in kept_keys:
            idx = kept_keys[key]
            winner = _choose_better_phrasing(kept[idx], word)
            loser = word if winner == kept[idx] else kept[idx]
            kept[idx] = winner
            report.add_prompt_change(
                PromptAuditEntry(
                    action="REMOVED_EXACT_DUP",
                    original_text=loser,
                    final_text=winner,
                    original_category=category_id,
                    destination_category=category_id,
                    reason="Exact or spelling/plural variant duplicate within category.",
                    classification="DUPLICATE",
                    confidence=1.0,
                )
            )
            continue

        # 2. Near-duplicate & ambiguous check against kept words
        matched_near = False
        for idx, existing in enumerate(kept):
            label, score = classify_pair_deterministic(existing, word)
            if label == "NEAR_DUPLICATE":
                winner = _choose_better_phrasing(existing, word)
                loser = word if winner == existing else existing
                kept[idx] = winner
                kept_keys[canonical_key(winner)] = idx
                report.add_prompt_change(
                    PromptAuditEntry(
                        action="REMOVED_NEAR_DUP",
                        original_text=loser,
                        final_text=winner,
                        original_category=category_id,
                        destination_category=category_id,
                        reason=f"Near-duplicate within category (fuzzy={score:.1f}).",
                        classification="DUPLICATE",
                        confidence=round(score / 100.0, 2),
                    )
                )
                matched_near = True
                break
            if label == "AMBIGUOUS":
                ambiguous_pairs.append((idx, len(kept), existing, word))
                break

        if not matched_near:
            kept_keys[key] = len(kept)
            kept.append(word)

    # 3. Batched semantic review for ambiguous pairs
    if ambiguous_pairs:
        pair_inputs = [(a, b) for _, _, a, b in ambiguous_pairs]
        decisions = classify_semantic_pairs_batch(pair_inputs, client=client, model=model)
        indices_to_remove: set[int] = set()
        for (_, cand_idx, existing, cand), dec in zip(ambiguous_pairs, decisions):
            if (
                dec["classification"] == "DUPLICATE"
                and dec.get("confidence", 0.0) >= 0.85
                and cand_idx not in indices_to_remove
            ):
                indices_to_remove.add(cand_idx)
                report.add_prompt_change(
                    PromptAuditEntry(
                        action="REMOVED_SEMANTIC_DUP",
                        original_text=cand,
                        final_text=existing,
                        original_category=category_id,
                        destination_category=category_id,
                        reason=dec.get("reason") or "Confirmed semantic duplicate.",
                        classification="DUPLICATE",
                        confidence=dec.get("confidence"),
                    )
                )
            else:
                report.add_manual_review(
                    category=category_id,
                    item=cand,
                    candidate_match=existing,
                    reason=dec.get("reason") or "Ambiguous similarity; retained for review.",
                )

        if indices_to_remove:
            kept = [w for i, w in enumerate(kept) if i not in indices_to_remove]

    return kept


def _deduplicate_across_categories(
    categories: list[dict[str, Any]],
    report: ValidationReport,
) -> list[dict[str, Any]]:
    """Ensure every prompt has one primary category across the catalogue."""
    # Map canonical_key -> list of (cat_index, cat_id, word)
    occurrences: dict[str, list[tuple[int, str, str]]] = {}
    for c_idx, cat in enumerate(categories):
        for w in cat["words"]:
            key = canonical_key(w)
            if key:
                occurrences.setdefault(key, []).append((c_idx, cat["id"], w))

    removals: dict[int, set[str]] = {}
    for key, locs in occurrences.items():
        if len(locs) <= 1:
            continue
        # Choose primary category by priority override, then earliest category
        best_loc = min(
            locs,
            key=lambda item: (CATEGORY_PRIORITY_OVERRIDES.get(item[1], 50), item[0]),
        )
        primary_c_idx, primary_id, primary_word = best_loc
        for c_idx, cid, word in locs:
            if c_idx == primary_c_idx:
                continue
            removals.setdefault(c_idx, set()).add(word)
            report.add_prompt_change(
                PromptAuditEntry(
                    action="MOVED",
                    original_text=word,
                    final_text=primary_word,
                    original_category=cid,
                    destination_category=primary_id,
                    reason=f"Cross-category duplicate; primary category is '{primary_id}'.",
                    classification="CROSS_CATEGORY_DUPLICATE",
                    confidence=1.0,
                )
            )

    for c_idx, words_to_drop in removals.items():
        cat = categories[c_idx]
        # Drop only matching occurrences while preserving order
        remaining = []
        dropped_counts: dict[str, int] = {}
        for w in cat["words"]:
            if w in words_to_drop and dropped_counts.get(w, 0) == 0:
                dropped_counts[w] = 1
                continue
            remaining.append(w)
        cat["words"] = remaining

    return categories


def validate_catalogue(
    existing_categories: list[dict[str, Any]],
    generated_categories: list[dict[str, Any]] | None = None,
    *,
    dry_run: bool = False,
    client: Any | None = None,
    model: str = "gemini-3.1-flash-lite",
) -> tuple[list[dict[str, Any]], ValidationReport, list[str]]:
    """Run full validation, deduplication, and curation on a catalogue.

    Returns (final_categories, report, fatal_errors).
    """
    report = ValidationReport(dry_run=dry_run)
    fatal_errors: list[str] = []

    if not isinstance(existing_categories, list) or not existing_categories:
        fatal_errors.append("Existing category.json must be a non-empty JSON array.")
        return ([], report, fatal_errors)

    for idx, cat in enumerate(existing_categories):
        fatal_errors.extend(_validate_raw_category_schema(cat, idx))

    if generated_categories:
        if not isinstance(generated_categories, list):
            fatal_errors.append("Generated candidates must be a JSON array.")
        else:
            for idx, cat in enumerate(generated_categories):
                fatal_errors.extend(_validate_raw_category_schema(cat, idx))

    if fatal_errors:
        return ([], report, fatal_errors)

    report.original_categories = len(existing_categories)
    report.original_prompts = sum(len(c.get("words", [])) for c in existing_categories)
    before_counts = {c["id"]: (c["title"], len(c.get("words", []))) for c in existing_categories}

    combined = list(existing_categories)
    if generated_categories:
        combined.extend(generated_categories)

    # Step 1: Safe category merging
    merged = _merge_similar_categories(combined, report)

    # Step 2: Prompt validation, rewriting, and within-category deduplication
    curated: list[dict[str, Any]] = []
    for cat in merged:
        cid = cat["id"]
        cat_out = dict(cat)
        cat_out["difficulty"] = str(cat_out["difficulty"]).lower()
        if cat_out.get("icon") not in ALLOWED_ICONS:
            report.add_manual_review(
                category=cid,
                item=str(cat_out.get("icon")),
                reason="Icon is not in standard ALLOWED_ICONS list.",
            )
        cat_out["fontColor"] = calculate_font_color(cat_out["color"])

        valid_words: list[str] = []
        for raw_w in cat_out["words"]:
            keep, final_w, classification, reason = validate_and_rewrite_prompt(raw_w, cid)
            if not keep or final_w is None:
                report.add_prompt_change(
                    PromptAuditEntry(
                        action="REMOVED_INVALID",
                        original_text=raw_w,
                        final_text=None,
                        original_category=cid,
                        destination_category=None,
                        reason=reason,
                        classification=classification,
                    )
                )
                continue
            if final_w != raw_w:
                report.add_prompt_change(
                    PromptAuditEntry(
                        action="REWRITTEN",
                        original_text=raw_w,
                        final_text=final_w,
                        original_category=cid,
                        destination_category=cid,
                        reason=reason,
                        classification=classification,
                    )
                )
            valid_words.append(final_w)

        deduped = _deduplicate_within_category(
            valid_words,
            cid,
            report,
            client=client,
            model=model,
        )
        cat_out["words"] = deduped
        curated.append(cat_out)

    # Step 3: Cross-category primary placement
    curated = _deduplicate_across_categories(curated, report)

    # Step 4: Retire any category that became empty after cleanup
    final_categories: list[dict[str, Any]] = []
    for cat in curated:
        if not cat["words"]:
            report.categories_retired.append(
                {
                    "id": cat["id"],
                    "title": cat["title"],
                    "reason": "Category had zero valid prompts remaining after validation.",
                }
            )
            continue
        cat["words"] = sorted(cat["words"], key=lambda s: s.lower())
        final_categories.append(cat)

    # Step 5: Final structural invariants check
    seen_ids: set[str] = set()
    for idx, cat in enumerate(final_categories):
        errs = _validate_raw_category_schema(cat, idx)
        if errs:
            fatal_errors.extend(errs)
        if cat["id"] in seen_ids:
            fatal_errors.append(f"Duplicate category ID '{cat['id']}' in final output.")
        seen_ids.add(cat["id"])

    if not final_categories:
        fatal_errors.append("Final validated catalogue is empty.")

    # Populate report summary
    report.final_categories = len(final_categories)
    report.final_prompts = sum(len(c["words"]) for c in final_categories)

    final_by_id = {c["id"]: c for c in final_categories}
    merged_retired_ids = {m["retired_id"] for m in report.categories_merged}
    retired_empty_ids = {r["id"] for r in report.categories_retired}

    for cid, (title, before_count) in before_counts.items():
        if cid in final_by_id:
            after_count = len(final_by_id[cid]["words"])
            status = "kept"
        elif cid in merged_retired_ids:
            after_count = 0
            status = "merged"
        elif cid in retired_empty_ids:
            after_count = 0
            status = "retired"
        else:
            after_count = 0
            status = "removed"
        report.category_summary.append(
            {
                "id": cid,
                "title": title,
                "before": before_count,
                "after": after_count,
                "status": status,
            }
        )

    for cat in final_categories:
        if cat["id"] not in before_counts:
            report.category_summary.append(
                {
                    "id": cat["id"],
                    "title": cat["title"],
                    "before": 0,
                    "after": len(cat["words"]),
                    "status": "added",
                }
            )

    return (final_categories, report, fatal_errors)


def write_outputs_safely(
    final_categories: list[dict[str, Any]],
    category_path: Path,
    metadata_path: Path,
    backup_file: Path,
    backup_dir: Path,
    content_url: str = config.CONTENT_URL,
) -> int:
    """Create backups, atomically replace category.json, and increment metadata.json."""
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamped_backup = backup_dir / f"category.backup.{timestamp}.json"

    if category_path.exists():
        original_text = category_path.read_text(encoding="utf-8")
        timestamped_backup.write_text(original_text, encoding="utf-8")
        backup_file.write_text(original_text, encoding="utf-8")

    tmp_path = category_path.with_suffix(".json.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(final_categories, f, indent=2, ensure_ascii=False)
            f.write("\n")

        # Re-read and verify temp file before atomic replace
        reloaded = load_json_file(tmp_path)
        if not isinstance(reloaded, list) or len(reloaded) != len(final_categories):
            raise ValueError("Temporary output verification failed: category count mismatch.")
        for idx, cat in enumerate(reloaded):
            errs = _validate_raw_category_schema(cat, idx)
            if errs:
                raise ValueError(f"Temporary output verification failed: {errs[0]}")

        os.replace(tmp_path, category_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    # Update metadata.json only after successful atomic replacement
    version = 1
    if metadata_path.exists():
        try:
            old_meta = load_json_file(metadata_path)
            if isinstance(old_meta, dict):
                version = int(old_meta.get("version", 0)) + 1
        except Exception:
            version = 1

    new_meta = {
        "version": version,
        "lastUpdated": datetime.datetime.now().isoformat(),
        "contentUrl": content_url,
    }
    meta_tmp = metadata_path.with_suffix(".json.tmp")
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(new_meta, f, indent=2)
    os.replace(meta_tmp, metadata_path)

    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, deduplicate, and curate LOL Charades category.json."
    )
    parser.add_argument(
        "--merge-generated",
        action="store_true",
        help="Merge generated_candidates.json before validating.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview validation without modifying category.json or metadata.json.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Write JSON and Markdown validation reports to reports/.",
    )
    parser.add_argument(
        "--use-gemini",
        action="store_true",
        help="Use Gemini for batched semantic review of ambiguous prompt pairs.",
    )
    parser.add_argument("--input", type=Path, default=config.CATEGORY_FILE)
    parser.add_argument("--candidates", type=Path, default=config.GENERATED_CANDIDATES_FILE)
    parser.add_argument("--metadata", type=Path, default=config.METADATA_FILE)
    args = parser.parse_args(argv)

    try:
        existing = load_json_file(args.input)
    except Exception as exc:
        print(f"Error loading {args.input}: {exc}", file=sys.stderr)
        return 1

    generated = None
    if args.merge_generated:
        if args.candidates.exists():
            try:
                generated = load_json_file(args.candidates)
            except Exception as exc:
                print(f"Error loading {args.candidates}: {exc}", file=sys.stderr)
                return 1
        else:
            print(f"Note: {args.candidates} not found; validating existing content only.")

    client = config.get_gemini_client() if args.use_gemini else None
    model = config.get_gemini_model()

    final_categories, report, errors = validate_catalogue(
        existing,
        generated,
        dry_run=args.dry_run,
        client=client,
        model=model,
    )

    if errors:
        print("Validation FAILED with fatal errors:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.report or not args.dry_run:
        report.save(config.LATEST_JSON_REPORT, config.LATEST_MD_REPORT)
        print(f"Reports saved to {config.LATEST_JSON_REPORT} and {config.LATEST_MD_REPORT}")

    if args.dry_run:
        print(
            f"[DRY-RUN] Categories: {report.original_categories} -> {report.final_categories} | "
            f"Prompts: {report.original_prompts} -> {report.final_prompts}"
        )
        return 0

    try:
        new_version = write_outputs_safely(
            final_categories,
            category_path=args.input,
            metadata_path=args.metadata,
            backup_file=config.BACKUP_FILE,
            backup_dir=config.BACKUP_DIR,
        )
    except Exception as exc:
        print(f"Error writing validated output: {exc}", file=sys.stderr)
        return 1

    print(
        f"Validation succeeded! Categories: {report.original_categories} -> {report.final_categories} | "
        f"Prompts: {report.original_prompts} -> {report.final_prompts} | "
        f"metadata.json version: {new_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
