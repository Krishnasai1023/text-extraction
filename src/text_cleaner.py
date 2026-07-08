"""Text normalization and OCR fusion utilities."""

from __future__ import annotations

from collections import Counter
import re
from dataclasses import dataclass
from typing import Iterable


_NA_PATTERN = re.compile(r"\bN\s*\.?\s*A\s*\.?\s*\b", re.IGNORECASE)
_NON_TEXT_PATTERN = re.compile(r"[^A-Z0-9%\s./-]+")
_MULTISPACE_PATTERN = re.compile(r"\s+")
_MULTI_PERCENT_PATTERN = re.compile(r"%+")
_LINE_SPLIT_PATTERN = re.compile(r"[\r\n;|]+")


@dataclass(frozen=True)
class OCRFusionResult:
    """Represents a fused OCR value and its source count."""

    value: str
    occurrences: int


class TextCleaner:
    """Normalize OCR text and merge overlapping label views."""

    @staticmethod
    def _to_text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and value != value:
            return ""
        text = str(value).strip()
        return text

    @classmethod
    def normalize_na(cls, value: object) -> str:
        text = cls._to_text(value)
        if not text:
            return ""
        if _NA_PATTERN.search(text):
            return "N/A"
        return text

    @classmethod
    def normalize_numeric(cls, value: object) -> str:
        text = cls._to_text(value).upper()
        if not text:
            return ""
        text = cls.normalize_na(text)
        if text == "N/A":
            return text
        text = text.replace(" ", "")
        text = _MULTI_PERCENT_PATTERN.sub("%", text)
        text = re.sub(r"[^0-9.%/-]", "", text)
        text = re.sub(r"\.(?=.*\.)", "", text)
        return text

    @classmethod
    def normalize_id(cls, value: object) -> str:
        text = cls._to_text(value).upper()
        if not text:
            return ""
        text = cls.normalize_na(text)
        if text == "N/A":
            return text
        return re.sub(r"[^A-Z0-9]", "", text)

    @classmethod
    def normalize_text(cls, value: object) -> str:
        text = cls._to_text(value).upper()
        if not text:
            return ""
        text = cls.normalize_na(text)
        if text == "N/A":
            return text
        text = _MULTI_PERCENT_PATTERN.sub("%", text)
        text = text.replace("&", " AND ")
        text = _NON_TEXT_PATTERN.sub(" ", text)
        text = _MULTISPACE_PATTERN.sub(" ", text).strip()
        return text

    @classmethod
    def normalize_for_matching(cls, value: object) -> str:
        text = cls.normalize_text(value)
        if not text:
            return ""
        return text

    @classmethod
    def split_ocr_lines(cls, value: object) -> list[str]:
        text = cls._to_text(value)
        if not text:
            return []
        pieces = [part.strip() for part in _LINE_SPLIT_PATTERN.split(text)]
        return [piece for piece in pieces if piece]

    @classmethod
    def looks_like_numeric(cls, value: object) -> bool:
        text = cls._to_text(value)
        if not text:
            return False
        return bool(re.fullmatch(r"[\d\s.,]+%?", text.replace("%", "%")))

    @classmethod
    def looks_like_id(cls, value: object) -> bool:
        text = cls._to_text(value).upper()
        if not text:
            return False
        candidate = cls.normalize_id(text)
        return len(candidate) >= 6 and any(character.isdigit() for character in candidate) and any(
            character.isalpha() for character in candidate
        )

    @classmethod
    def is_meaningful_unique_value(cls, value: str) -> bool:
        if not value:
            return False
        if value == "N/A":
            return True
        return len(value) >= 4 and bool(re.search(r"[A-Z0-9]", value))

    @classmethod
    def fuse_ocr_views(cls, views: dict[str, str]) -> list[str]:
        """Merge OCR outputs from multiple label views without concatenating blindly."""

        counts: Counter[str] = Counter()
        first_seen_order: dict[str, int] = {}
        display_values: dict[str, str] = {}
        order = 0

        for view_name in ("left", "center", "right"):
            view_text = views.get(view_name, "")
            for line in cls.split_ocr_lines(view_text):
                normalized = cls.normalize_text(line)
                if not normalized:
                    continue
                counts[normalized] += 1
                display_values.setdefault(normalized, normalized)
                if normalized not in first_seen_order:
                    first_seen_order[normalized] = order
                    order += 1

        ranked_candidates = sorted(
            counts.keys(),
            key=lambda item: (
                -counts[item],
                -len(item),
                first_seen_order.get(item, 0),
            ),
        )

        fused: list[str] = []
        for candidate in ranked_candidates:
            if counts[candidate] >= 2 or cls.is_meaningful_unique_value(candidate):
                if candidate not in fused:
                    fused.append(display_values[candidate])

        return fused
