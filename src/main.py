"""Terminal entrypoint for pharmaceutical label QA verification."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detect_and_ocr import IMAGE_PATH as DEFAULT_IMAGE_PATH
from detect_and_ocr import run_detection_and_ocr
from matcher import ExcelMatcher, OpenRouterVerifier
from report_generator import QAReportGenerator
from text_cleaner import TextCleaner
from utils import configure_logging, ensure_directory


def _print_header() -> None:
    print("\n==================================================")
    print("PHARMACEUTICAL LABEL QA VERIFICATION")
    print("==================================================\n")


def _resolve_image_path() -> str:
    env_path = os.environ.get("PHARMA_LABEL_IMAGE_PATH", "").strip()
    if env_path and Path(env_path).exists():
        return env_path

    if Path(DEFAULT_IMAGE_PATH).exists():
        return DEFAULT_IMAGE_PATH

    dataset_root = PROJECT_ROOT / "dataset" / "images"
    fallback_patterns = ["**/*.jpg", "**/*.jpeg", "**/*.png"]
    for pattern in fallback_patterns:
        for candidate in sorted(dataset_root.glob(pattern)):
            if candidate.is_file():
                return str(candidate)

    return DEFAULT_IMAGE_PATH


def main() -> int:
    logs_dir = ensure_directory(PROJECT_ROOT / "logs")
    output_reports_dir = ensure_directory(PROJECT_ROOT / "output" / "reports")
    configure_logging(logs_dir / "qa_pipeline.log")

    excel_path = PROJECT_ROOT / "src" / "data" / "Sample_Data.xlsx"
    image_path = _resolve_image_path()
    report_path = output_reports_dir / "QA_Report.xlsx"

    _print_header()

    try:
        print("Loading Image...")
        ocr_views = run_detection_and_ocr(image_path=image_path, verbose=True)
        print("YOLO Detection Completed")
        print("OCR Extraction Completed")

        print("Cleaning OCR...")
        cleaned_views = {name: TextCleaner.normalize_text(text) for name, text in ocr_views.items()}

        print("Merging OCR Results...")
        fused_values = TextCleaner.fuse_ocr_views(cleaned_views)
        if not fused_values:
            logging.warning("No OCR text was produced by the detector; continuing with an empty match set.")

        print("Reading Excel...")
        if not excel_path.exists():
            raise FileNotFoundError(f"Excel master dataset not found: {excel_path}")

        ai_verifier = OpenRouterVerifier(api_key=os.environ.get("OPENROUTER_API_KEY"), model=os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"))
        matcher = ExcelMatcher.from_excel(excel_path, ai_verifier=ai_verifier)

        print("Matching...")
        results = matcher.match_ocr_values(fused_values)

        matched_fields = 0
        for result in results:
            status_line = f"Checking {result.field_name} .... {result.status}"
            print(status_line)
            logging.info(
                "Field=%s | OCR=%s | Matched=%s | Column=%s | Score=%.1f | Status=%s",
                result.field_name,
                result.ocr_value,
                result.matched_excel_value,
                result.matched_column,
                result.match_score,
                result.status,
            )
            if result.status == "PASS":
                matched_fields += 1

        total_fields = len(results)
        overall_accuracy = (matched_fields / total_fields * 100.0) if total_fields else 0.0
        final_result = "PASS" if overall_accuracy >= 60.0 else "FAIL"

        report_generator = QAReportGenerator()
        report_generator.generate(
            results=results,
            output_path=report_path,
            total_fields=total_fields,
            matched_fields=matched_fields,
            overall_accuracy=overall_accuracy,
            final_result=final_result,
        )

        print("--------------------------------------------")
        print(f"Overall Accuracy : {overall_accuracy:.1f}%")
        print(f"Final Result : {final_result}")
        print(f"QA Report Saved:\n{report_path}")
        print("==================================================")
        return 0
    except Exception as exc:
        logging.exception("QA verification failed")
        print(f"\nERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
