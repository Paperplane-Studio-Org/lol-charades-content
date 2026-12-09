"""Automated offline unit tests for the LOL Charades two-stage pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import content_similarity
import generate_categories
import validate_categories


def _make_cat(
    cid: str,
    title: str,
    words: list[str],
    *,
    difficulty: str = "easy",
    is_locked: bool = False,
) -> dict:
    return {
        "id": cid,
        "title": title,
        "description": f"Description for {title}",
        "icon": "star",
        "color": "0xFF2196F3",
        "difficulty": difficulty,
        "isLocked": is_locked,
        "tag": "Test",
        "words": words,
    }


def test_exact_case_punctuation_and_spelling_duplicates():
    cats = [
        _make_cat(
            "bollywood_hits",
            "Bollywood Movies",
            [
                "Andaz Apna Apna",
                "Andaaz Apna Apna",
                "Badhai Ho",
                "Badhaai Ho",
                "chak de india",
                "Chak De India!",
            ],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    words = final[0]["words"]
    assert len(words) == 3
    assert report.exact_duplicates_removed == 3


def test_singular_plural_variants():
    cats = [
        _make_cat(
            "global_cuisines",
            "Global Cuisines",
            ["Donut", "Donuts", "Spring Roll", "Spring Rolls", "Pancake", "Pancakes"],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    assert len(final[0]["words"]) == 3
    assert report.exact_duplicates_removed == 3


def test_distinct_action_preservation():
    cats = [
        _make_cat(
            "animals_wild",
            "Animal Kingdom",
            [
                "Elephant",
                "Elephant Trumpeting",
                "Monkey",
                "Monkey Swinging",
                "Dog Wagging Tail",
                "Dog Chasing Its Tail",
                "Watching Movie",
                "Watching TV",
            ],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    assert len(final[0]["words"]) == 8
    assert report.exact_duplicates_removed == 0
    assert report.near_duplicates_removed == 0


def test_fuzzy_near_duplicate_removal():
    cats = [
        _make_cat(
            "daily_actions",
            "Daily Actions",
            ["Brushing Teeth", "Brushng Teeth"],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    assert len(final[0]["words"]) == 1
    assert report.near_duplicates_removed == 1


def test_semantic_duplicate_with_mocked_gemini():
    mock_client = MagicMock()
    payload = [
        {
            "index": 0,
            "classification": "DUPLICATE",
            "confidence": 0.95,
            "reason": "Same acting concept.",
        }
    ]
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(payload)
    )

    cats = [
        _make_cat(
            "daily_actions",
            "Daily Actions",
            ["Celebrating Victory", "Victory Celebration"],
        )
    ]
    # Ensure deterministic classifier treats this pair as AMBIGUOUS or NEAR_DUPLICATE
    label, _ = content_similarity.classify_pair_deterministic(
        "Celebrating Victory", "Victory Celebration"
    )
    assert label in {"AMBIGUOUS", "NEAR_DUPLICATE"}

    # Directly test batched semantic classification with mocked Gemini
    decisions = content_similarity.classify_semantic_pairs_batch(
        [("Celebrating Victory", "Victory Celebration")],
        client=mock_client,
    )
    assert decisions[0]["classification"] == "DUPLICATE"
    assert decisions[0]["confidence"] == 0.95

    final, report, errors = validate_categories.validate_catalogue(
        cats, client=mock_client
    )
    assert not errors
    assert len(final[0]["words"]) == 1


def test_offline_mode_retains_ambiguous_pairs():
    decisions = content_similarity.classify_semantic_pairs_batch(
        [("Running Fast", "Sprinting")],
        client=None,
    )
    assert len(decisions) == 1
    assert decisions[0]["classification"] == "RELATED_BUT_DISTINCT"
    assert decisions[0]["flagged"] is True


def test_weak_prompt_detection_and_rewriting():
    cats = [
        _make_cat(
            "daily_actions",
            "Daily Actions",
            ["Victory", "Drama", "Scene", "Brushing Teeth"],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    words = final[0]["words"]
    assert "Celebrating a Victory" in words
    assert "Acting in a Drama" in words
    assert "Brushing Teeth" in words
    assert "Scene" not in words
    assert report.prompts_rewritten == 2
    assert report.invalid_prompts_removed == 1


def test_english_only_validation():
    cats = [
        _make_cat(
            "hindi_punches",
            "Hindi Punch Dialogues",
            ["Mogambo Khush Hua", "मोगैम्बो खुश हुआ", "All Is Well"],
        )
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    assert final[0]["words"] == ["All Is Well", "Mogambo Khush Hua"]
    assert report.invalid_prompts_removed == 1


def test_category_merge_preserves_survivor_id_and_records_retired():
    cats = [
        _make_cat(
            "bollywood_hits",
            "Bollywood Movies",
            ["3 Idiots", "Dangal"],
            is_locked=False,
        ),
        _make_cat(
            "bollywood_movies",
            "Bollywood Hits",
            ["3 Idiots", "Lagaan"],
            is_locked=True,
        ),
    ]
    final, report, errors = validate_categories.validate_catalogue(cats)
    assert not errors
    assert len(final) == 1
    assert final[0]["id"] == "bollywood_hits"
    assert sorted(final[0]["words"]) == ["3 Idiots", "Dangal", "Lagaan"]
    assert len(report.categories_merged) == 1
    assert report.categories_merged[0]["retired_id"] == "bollywood_movies"
    assert report.categories_merged[0]["survivor_id"] == "bollywood_hits"


def test_invalid_json_handling_preserves_files(tmp_path: Path):
    cat_file = tmp_path / "category.json"
    meta_file = tmp_path / "metadata.json"
    cat_file.write_text("{invalid json", encoding="utf-8")
    meta_file.write_text(json.dumps({"version": 10}), encoding="utf-8")

    rc = validate_categories.main(
        ["--input", str(cat_file), "--metadata", str(meta_file)]
    )
    assert rc != 0
    assert cat_file.read_text(encoding="utf-8") == "{invalid json"
    assert json.loads(meta_file.read_text(encoding="utf-8"))["version"] == 10


def test_backup_atomic_write_and_metadata_increment(tmp_path: Path):
    cat_file = tmp_path / "category.json"
    meta_file = tmp_path / "metadata.json"
    backup_file = tmp_path / "category.backup.json"
    backup_dir = tmp_path / "backups"

    initial = [_make_cat("animals_wild", "Animal Kingdom", ["Lion", "Tiger", "Lion"])]
    cat_file.write_text(json.dumps(initial), encoding="utf-8")
    meta_file.write_text(json.dumps({"version": 5}), encoding="utf-8")

    final, report, errors = validate_categories.validate_catalogue(initial)
    assert not errors

    new_ver = validate_categories.write_outputs_safely(
        final,
        category_path=cat_file,
        metadata_path=meta_file,
        backup_file=backup_file,
        backup_dir=backup_dir,
    )
    assert new_ver == 6
    assert backup_file.exists()
    assert len(list(backup_dir.glob("category.backup.*.json"))) == 1
    assert json.loads(meta_file.read_text(encoding="utf-8"))["version"] == 6
    saved_cats = json.loads(cat_file.read_text(encoding="utf-8"))
    assert saved_cats[0]["words"] == ["Lion", "Tiger"]


def test_dry_run_does_not_modify_files(tmp_path: Path, monkeypatch):
    cat_file = tmp_path / "category.json"
    meta_file = tmp_path / "metadata.json"
    original_cats = [_make_cat("animals_wild", "Animal Kingdom", ["Lion", "Lion"])]
    original_meta = {"version": 7}

    cat_text = json.dumps(original_cats)
    meta_text = json.dumps(original_meta)
    cat_file.write_text(cat_text, encoding="utf-8")
    meta_file.write_text(meta_text, encoding="utf-8")

    monkeypatch.setattr(validate_categories.config, "LATEST_JSON_REPORT", tmp_path / "r.json")
    monkeypatch.setattr(validate_categories.config, "LATEST_MD_REPORT", tmp_path / "r.md")

    rc = validate_categories.main(
        ["--dry-run", "--report", "--input", str(cat_file), "--metadata", str(meta_file)]
    )
    assert rc == 0
    assert cat_file.read_text(encoding="utf-8") == cat_text
    assert meta_file.read_text(encoding="utf-8") == meta_text
    assert (tmp_path / "r.json").exists()
    assert (tmp_path / "r.md").exists()


def test_generation_module_with_mocked_gemini_does_not_modify_category_json(
    tmp_path: Path, monkeypatch
):
    cat_file = tmp_path / "category.json"
    out_file = tmp_path / "generated_candidates.json"
    original = [_make_cat("animals_wild", "Animal Kingdom", ["Lion", "Tiger"])]
    cat_file.write_text(json.dumps(original), encoding="utf-8")

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "id": "animals_wild",
                "title": "Animal Kingdom",
                "description": "Description for Animal Kingdom",
                "icon": "pets",
                "color": "0xFF2196F3",
                "difficulty": "easy",
                "isLocked": False,
                "words": ["Lion", "Elephant Trumpeting", "Cheetah Running"],
            }
        )
    )
    monkeypatch.setattr(generate_categories.config, "get_gemini_client", lambda: mock_client)

    rc = generate_categories.main(
        [
            "--regenerate-category",
            "animals_wild",
            "--input",
            str(cat_file),
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    # Original category.json untouched
    assert json.loads(cat_file.read_text(encoding="utf-8")) == original
    # Candidates saved to generated_candidates.json with existing 'Lion' filtered out
    cands = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(cands) == 1
    assert cands[0]["words"] == ["Elephant Trumpeting", "Cheetah Running"]
