"""QA report generation for pharmaceutical label verification."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from matcher import MatchResult


class QAReportGenerator:
    """Write the verification results to the required Excel report."""

    headers = [
        "Field Name",
        "OCR Value",
        "Matched Excel Value",
        "Matched Column",
        "Match Score",
        "Status",
        "Remarks",
    ]

    def generate(
        self,
        results: list[MatchResult],
        output_path: str | Path,
        total_fields: int,
        matched_fields: int,
        overall_accuracy: float,
        final_result: str,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = "QA Report"

        header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)

        for column_index, header in enumerate(self.headers, start=1):
            cell = worksheet.cell(row=1, column=column_index, value=header)
            cell.fill = header_fill
            cell.font = header_font

        for row_index, result in enumerate(results, start=2):
            worksheet.cell(row=row_index, column=1, value=result.field_name)
            worksheet.cell(row=row_index, column=2, value=result.ocr_value)
            worksheet.cell(row=row_index, column=3, value=result.matched_excel_value)
            worksheet.cell(row=row_index, column=4, value=result.matched_column)
            worksheet.cell(row=row_index, column=5, value=result.match_score)
            worksheet.cell(row=row_index, column=6, value=result.status)
            worksheet.cell(row=row_index, column=7, value=result.remarks)

        summary_start_row = len(results) + 4
        summary_rows = [
            ("Total Fields", total_fields),
            ("Matched Fields", matched_fields),
            ("Overall Accuracy", f"{overall_accuracy:.1f}%"),
            ("Final Result", final_result),
        ]

        for offset, (label, value) in enumerate(summary_rows):
            worksheet.cell(row=summary_start_row + offset, column=1, value=label)
            worksheet.cell(row=summary_start_row + offset, column=2, value=value)

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = f"A1:G{len(results) + 1}"

        for column_cells in worksheet.columns:
            max_length = 0
            column_letter = get_column_letter(column_cells[0].column)
            for cell in column_cells:
                cell_value = "" if cell.value is None else str(cell.value)
                max_length = max(max_length, len(cell_value))
            worksheet.column_dimensions[column_letter].width = min(max_length + 4, 60)

        workbook.save(output_path)
        return output_path
