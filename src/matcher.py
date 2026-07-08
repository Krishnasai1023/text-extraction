"""Workbook matching logic for pharmaceutical QA verification."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from text_cleaner import TextCleaner


MATCH_THRESHOLD = 92
AI_FALLBACK_THRESHOLD = 70


@dataclass(frozen=True)
class MatchResult:
    """Single QA verification outcome."""

    field_name: str
    ocr_value: str
    matched_excel_value: str
    matched_column: str
    match_score: float
    status: str
    remarks: str


@dataclass(frozen=True)
class MatchCandidate:
    row_index: int
    field_name: str
    matched_value: str
    matched_column: str
    score: float
    reason: str
    status: str
    remarks: str = ""


class OpenRouterVerifier:
    """Optional AI fallback for ambiguous OCR comparisons."""

    def __init__(self, api_key: Optional[str], model: str = "openai/gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def verify(self, ocr_value: str, candidate_value: str) -> tuple[bool, str]:
        if not self.enabled:
            return False, ""

        prompt = (
            "You are verifying OCR against a pharmaceutical master record. "
            "Answer only with JSON containing same_entity (true/false) and reason. "
            f"OCR: {ocr_value}\nCandidate: {candidate_value}"
        )

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": "Return only compact JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0,
                },
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            reason = content.strip()
            parsed = self._parse_json_response(content)
            same_entity = bool(parsed.get("same_entity", False)) if parsed else False
            if parsed and parsed.get("reason"):
                reason = str(parsed["reason"])
            return same_entity, reason
        except Exception:
            return False, ""

    @staticmethod
    def _parse_json_response(content: str) -> dict[str, object]:
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.replace("json", "", 1).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
        return {}


class ExcelMatcher:
    """Match OCR values against every column in each workbook row."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        threshold: int = MATCH_THRESHOLD,
        ai_verifier: Optional[OpenRouterVerifier] = None,
    ) -> None:
        self.dataframe = dataframe.fillna("")
        self.threshold = threshold
        self.ai_verifier = ai_verifier

    @classmethod
    def from_excel(cls, file_path: str | Path, ai_verifier: Optional[OpenRouterVerifier] = None) -> "ExcelMatcher":
        dataframe = pd.read_excel(file_path)
        return cls(dataframe=dataframe, ai_verifier=ai_verifier)

    def match_ocr_values(self, ocr_values: list[str]) -> list[MatchResult]:
        results: list[MatchResult] = []
        for index, ocr_value in enumerate(ocr_values, start=1):
            field_name = f"Field {index}"
            match = self._match_single_value(ocr_value, fallback_field_name=field_name)
            results.append(
                MatchResult(
                    field_name=match.field_name,
                    ocr_value=ocr_value,
                    matched_excel_value=match.matched_value,
                    matched_column=match.matched_column,
                    match_score=match.score,
                    status=match.status,
                    remarks=match.remarks,
                )
            )
        return results

    def _column_name(self, column_index: int) -> str:
        column_name = str(self.dataframe.columns[column_index]).strip()
        if column_name and column_name.lower() != "nan":
            return column_name
        return f"Column {column_index + 1}"

    def _infer_field_name(self, row: pd.Series, fallback_field_name: str) -> str:
        first_value = TextCleaner.normalize_text(row.iloc[0]) if len(row) else ""
        if first_value and len([value for value in row.tolist() if str(value).strip()]) > 1:
            return first_value
        return fallback_field_name

    def _match_single_value(self, ocr_value: str, fallback_field_name: str) -> MatchCandidate:
        normalized_ocr_text = TextCleaner.normalize_for_matching(ocr_value)
        normalized_ocr_numeric = TextCleaner.normalize_numeric(ocr_value)
        normalized_ocr_id = TextCleaner.normalize_id(ocr_value)

        best_candidate: Optional[MatchCandidate] = None

        for row_index, row in self.dataframe.iterrows():
            field_name = self._infer_field_name(row, fallback_field_name)

            for column_index, raw_cell_value in enumerate(row.tolist()):
                cell_value = str(raw_cell_value).strip()
                if not cell_value or cell_value.lower() == "nan":
                    continue

                matched_column = self._column_name(column_index)
                candidate = self._compare_values(
                    ocr_value=ocr_value,
                    normalized_ocr_text=normalized_ocr_text,
                    normalized_ocr_numeric=normalized_ocr_numeric,
                    normalized_ocr_id=normalized_ocr_id,
                    cell_value=cell_value,
                    matched_column=matched_column,
                    field_name=field_name,
                    row_index=row_index,
                )

                if candidate and candidate.score >= self.threshold:
                    return candidate

                if candidate and candidate.score >= AI_FALLBACK_THRESHOLD:
                    if best_candidate is None or candidate.score > best_candidate.score or (
                        candidate.score == best_candidate.score and len(candidate.matched_value) > len(best_candidate.matched_value)
                    ):
                        best_candidate = candidate

        if best_candidate and self.ai_verifier and self.ai_verifier.enabled:
            same_entity, reason = self.ai_verifier.verify(ocr_value, best_candidate.matched_value)
            if same_entity:
                return MatchCandidate(
                    row_index=best_candidate.row_index,
                    field_name=best_candidate.field_name,
                    matched_value=best_candidate.matched_value,
                    matched_column=best_candidate.matched_column,
                    score=best_candidate.score,
                    reason=best_candidate.reason,
                    status="PASS",
                    remarks=f"AI fallback confirmed. {reason}" if reason else "AI fallback confirmed.",
                )

        if best_candidate:
            return best_candidate

        return MatchCandidate(
            row_index=-1,
            field_name=fallback_field_name,
            matched_value="",
            matched_column="",
            score=0.0,
            reason="No match found",
            status="FAIL",
            remarks="No workbook value met the matching rules.",
        )

    def _compare_values(
        self,
        *,
        ocr_value: str,
        normalized_ocr_text: str,
        normalized_ocr_numeric: str,
        normalized_ocr_id: str,
        cell_value: str,
        matched_column: str,
        field_name: str,
        row_index: int,
    ) -> Optional[MatchCandidate]:
        normalized_cell_text = TextCleaner.normalize_for_matching(cell_value)
        normalized_cell_numeric = TextCleaner.normalize_numeric(cell_value)
        normalized_cell_id = TextCleaner.normalize_id(cell_value)

        if normalized_ocr_text == "N/A" and normalized_cell_text == "N/A":
            return MatchCandidate(
                row_index=row_index,
                field_name=field_name,
                matched_value=cell_value,
                matched_column=matched_column,
                score=100.0,
                reason="Normalized N/A match",
                status="PASS",
            )

        if normalized_ocr_numeric and normalized_cell_numeric:
            if normalized_ocr_numeric == normalized_cell_numeric:
                return MatchCandidate(
                    row_index=row_index,
                    field_name=field_name,
                    matched_value=cell_value,
                    matched_column=matched_column,
                    score=100.0,
                    reason="Numeric exact match",
                    status="PASS",
                )

        if TextCleaner.looks_like_id(ocr_value) or TextCleaner.looks_like_id(cell_value):
            if normalized_ocr_id == normalized_cell_id:
                return MatchCandidate(
                    row_index=row_index,
                    field_name=field_name,
                    matched_value=cell_value,
                    matched_column=matched_column,
                    score=100.0,
                    reason="ID exact match",
                    status="PASS",
                )

            if normalized_ocr_id and normalized_cell_id and Levenshtein.distance(normalized_ocr_id, normalized_cell_id) <= 1:
                return MatchCandidate(
                    row_index=row_index,
                    field_name=field_name,
                    matched_value=cell_value,
                    matched_column=matched_column,
                    score=95.0,
                    reason="ID Levenshtein distance <= 1",
                    status="PASS",
                )

            return None

        if normalized_ocr_text and normalized_cell_text:
            if normalized_ocr_text == normalized_cell_text:
                return MatchCandidate(
                    row_index=row_index,
                    field_name=field_name,
                    matched_value=cell_value,
                    matched_column=matched_column,
                    score=100.0,
                    reason="Exact text match",
                    status="PASS",
                )

            score = float(fuzz.token_set_ratio(normalized_ocr_text, normalized_cell_text))
            if score >= AI_FALLBACK_THRESHOLD:
                reason = "Fuzzy text match"
                remarks = ""
                if score < self.threshold:
                    remarks = "Near-threshold fuzzy match; AI fallback available."
                return MatchCandidate(
                    row_index=row_index,
                    field_name=field_name,
                    matched_value=cell_value,
                    matched_column=matched_column,
                    score=score,
                    reason=reason,
                    status="PASS" if score >= self.threshold else "REVIEW",
                    remarks=remarks,
                )

        return None
