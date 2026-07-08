import os
import pkgutil
from importlib.machinery import FileFinder
from collections import defaultdict
from functools import lru_cache
from typing import Dict, Iterable, List, cast

# PaddleOCR fixes
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "local")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if not hasattr(pkgutil, "ImpImporter"):
    if not hasattr(FileFinder, "find_module"):
        def _find_module(self, fullname, path=None):  # type: ignore[override]
            spec = self.find_spec(fullname)
            return None if spec is None else spec.loader

        FileFinder.find_module = _find_module  # type: ignore[attr-defined]
    pkgutil.ImpImporter = FileFinder  # type: ignore[attr-defined]

import cv2
from paddleocr import PaddleOCR
from ultralytics import YOLO


MODEL_PATH = r"C:\Users\KRISHNA SAI\Downloads\Exraction\Exraction\runs\detect\train-7\weights\best.pt"
IMAGE_PATH = r"C:\Users\KRISHNA SAI\Downloads\WhatsApp Image 2026-07-03 at 12.26.51.jpeg"
OUTPUT_DIR = r"C:\Users\KRISHNA SAI\Downloads\Exraction\Exraction\outputs\ocr_results"


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _classify_position(box_center_x: int, img_width: int) -> str:
    left_boundary = img_width / 3
    right_boundary = img_width * 2 / 3
    if box_center_x < left_boundary:
        return "left"
    if box_center_x > right_boundary:
        return "right"
    return "center"


@lru_cache(maxsize=1)
def _load_models(model_path: str) -> tuple[YOLO, PaddleOCR]:
    model = YOLO(model_path)
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        device="cpu",
    )
    return model, ocr


def run_detection_and_ocr(
    image_path: str = IMAGE_PATH,
    model_path: str = MODEL_PATH,
    output_dir: str = OUTPUT_DIR,
    verbose: bool = True,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)

    model, ocr = _load_models(model_path)

    img = cv2.imread(image_path)
    if img is None:
        raise Exception(f"Cannot read image: {image_path}")

    img_height, img_width = img.shape[:2]
    _ = img_height

    results = model.predict(source=image_path, conf=0.25, verbose=False, device="cpu")

    extracted_by_position: dict[str, List[str]] = defaultdict(list)
    all_text: List[str] = []

    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue
        boxes_iterable = cast(Iterable, boxes)

        for i, box in enumerate(boxes_iterable):
            conf = float(box.conf[0])
            if conf < 0.25:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            box_center_x = (x1 + x2) // 2
            position = _classify_position(box_center_x, img_width)
            if position in {"left", "right"}:
                crop_for_ocr = cv2.flip(crop, 1)
            else:
                crop_for_ocr = crop

            crop_path = os.path.join(output_dir, f"label_{i + 1}.jpg")
            cv2.imwrite(crop_path, crop_for_ocr)

            extracted_text: List[str] = []
            try:
                result = ocr.predict(crop_for_ocr)
                if result and result[0]:
                    for line in result[0]:
                        text = line[1][0]
                        score = line[1][1]
                        if score > 0.50 and len(text.strip()) > 1:
                            extracted_text.append(text)
            except Exception as exc:
                print(f"OCR Error Label {i + 1}: {exc}")

            if extracted_text:
                if verbose:
                    print("\n" + "=" * 50)
                    print(f"Label {i + 1} ({position.title()})")
                    print("=" * 50)
                    for txt in extracted_text:
                        print(txt)

                extracted_by_position[position].extend(extracted_text)
                all_text.extend(extracted_text)

            txt_path = os.path.join(output_dir, f"label_{i + 1}.txt")
            with open(txt_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(extracted_text))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"Label {i + 1}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    annotated_path = os.path.join(output_dir, "detected_labels.jpg")
    cv2.imwrite(annotated_path, img)

    combined_text_file = os.path.join(output_dir, "all_extracted_text.txt")
    with open(combined_text_file, "w", encoding="utf-8") as handle:
        handle.write("\n".join(all_text))

    result = {
        "left": "\n".join(_dedupe_preserve_order(extracted_by_position.get("left", []))),
        "center": "\n".join(_dedupe_preserve_order(extracted_by_position.get("center", []))),
        "right": "\n".join(_dedupe_preserve_order(extracted_by_position.get("right", []))),
    }

    if verbose:
        print("\n===================================")
        print("OCR COMPLETED")
        print(f"Results saved to:\n{output_dir}")
        print("===================================")

    return result


if __name__ == "__main__":
    run_detection_and_ocr()