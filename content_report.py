"""Audit report generation (JSON + Markdown) for LOL Charades validation."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PromptAuditEntry:
    """Audit record for a removed, rewritten, or moved prompt."""

    action: str  # REMOVED_EXACT_DUP, REMOVED_NEAR_DUP, REMOVED_SEMANTIC_DUP, REMOVED_INVALID, REWRITTEN, MOVED
    original_text: str
    final_text: str | None
    original_category: str
    destination_category: str | None
    reason: str
    classification: str
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "original_text": self.original_text,
            "final_text": self.final_text,
            "original_category": self.original_category,
            "destination_category": self.destination_category,
            "reason": self.reason,
            "classification": self.classification,
            "confidence": self.confidence,
        }


@dataclass
class ValidationReport:
    """Structured validation and curation audit report."""

    generated_at: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    dry_run: bool = False
    original_categories: int = 0
    final_categories: int = 0
    original_prompts: int = 0
    final_prompts: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    semantic_duplicates_removed: int = 0
    invalid_prompts_removed: int = 0
    prompts_rewritten: int = 0
    prompts_moved: int = 0
    categories_merged: list[dict[str, Any]] = field(default_factory=list)
    categories_retired: list[dict[str, Any]] = field(default_factory=list)
    category_summary: list[dict[str, Any]] = field(default_factory=list)
    prompt_changes: list[PromptAuditEntry] = field(default_factory=list)
    manual_review: list[dict[str, Any]] = field(default_factory=list)

    def add_prompt_change(self, entry: PromptAuditEntry) -> None:
        self.prompt_changes.append(entry)
        if entry.action == "REMOVED_EXACT_DUP":
            self.exact_duplicates_removed += 1
        elif entry.action == "REMOVED_NEAR_DUP":
            self.near_duplicates_removed += 1
        elif entry.action == "REMOVED_SEMANTIC_DUP":
            self.semantic_duplicates_removed += 1
        elif entry.action == "REMOVED_INVALID":
            self.invalid_prompts_removed += 1
        elif entry.action == "REWRITTEN":
            self.prompts_rewritten += 1
        elif entry.action == "MOVED":
            self.prompts_moved += 1

    def add_manual_review(
        self,
        category: str,
        item: str,
        reason: str,
        candidate_match: str | None = None,
    ) -> None:
        self.manual_review.append(
            {
                "category": category,
                "item": item,
                "reason": reason,
                "candidate_match": candidate_match,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "dry_run": self.dry_run,
            "summary": {
                "original_categories": self.original_categories,
                "final_categories": self.final_categories,
                "original_prompts": self.original_prompts,
                "final_prompts": self.final_prompts,
                "exact_duplicates_removed": self.exact_duplicates_removed,
                "near_duplicates_removed": self.near_duplicates_removed,
                "semantic_duplicates_removed": self.semantic_duplicates_removed,
                "invalid_prompts_removed": self.invalid_prompts_removed,
                "prompts_rewritten": self.prompts_rewritten,
                "prompts_moved": self.prompts_moved,
                "categories_merged": len(self.categories_merged),
                "categories_retired": len(self.categories_retired),
                "manual_review_count": len(self.manual_review),
            },
            "categories_merged": self.categories_merged,
            "categories_retired": self.categories_retired,
            "category_summary": self.category_summary,
            "manual_review": self.manual_review,
            "prompt_changes": [e.to_dict() for e in self.prompt_changes],
        }

    def to_markdown(self) -> str:
        lines = [
            "# LoL Charades Content Validation Report",
            "",
            f"- Generated at: `{self.generated_at}`",
            f"- Mode: `{'dry-run' if self.dry_run else 'applied'}`",
            "",
            "## Summary",
            "",
            f"- Original categories: {self.original_categories}",
            f"- Final categories: {self.final_categories}",
            f"- Original prompts: {self.original_prompts}",
            f"- Final prompts: {self.final_prompts}",
            f"- Exact duplicates removed: {self.exact_duplicates_removed}",
            f"- Near duplicates removed: {self.near_duplicates_removed}",
            f"- Semantic duplicates removed: {self.semantic_duplicates_removed}",
            f"- Invalid prompts removed: {self.invalid_prompts_removed}",
            f"- Weak prompts rewritten: {self.prompts_rewritten}",
            f"- Prompts moved: {self.prompts_moved}",
            f"- Categories merged: {len(self.categories_merged)}",
            f"- Categories retired: {len(self.categories_retired)}",
            "",
            "## Category Summary",
            "",
        ]
        for cat in self.category_summary:
            status = cat.get("status", "kept")
            lines.append(
                f"- {cat['title']} (`{cat['id']}`): {cat['before']} -> {cat['after']} [{status}]"
            )

        if self.categories_merged:
            lines.extend(["", "## Merged Categories", ""])
            for m in self.categories_merged:
                lines.append(
                    f"- `{m['retired_id']}` ({m['retired_title']}) -> "
                    f"`{m['survivor_id']}` ({m['survivor_title']}): {m['reason']}"
                )

        if self.categories_retired:
            lines.extend(["", "## Retired Categories", ""])
            for r in self.categories_retired:
                lines.append(f"- `{r['id']}` ({r['title']}): {r['reason']}")

        lines.extend(["", "## Manual Review Required", ""])
        if self.manual_review:
            for item in self.manual_review[:100]:
                match_str = (
                    f" (vs `{item['candidate_match']}`)"
                    if item.get("candidate_match")
                    else ""
                )
                lines.append(
                    f"- [{item['category']}] `{item['item']}`{match_str}: {item['reason']}"
                )
            if len(self.manual_review) > 100:
                lines.append(
                    f"- ... and {len(self.manual_review) - 100} more (see JSON report)"
                )
        else:
            lines.append("- None")

        return "\n".join(lines) + "\n"

    def save(self, json_path: Path, md_path: Path | None = None) -> None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        if md_path is not None:
            md_path.parent.mkdir(parents=True, exist_ok=True)
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(self.to_markdown())
