"""Run PaddleOCR in its isolated Python environment; image bytes stay local."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, UnidentifiedImageError


TILE_SIZE = 2048
TILE_OVERLAP = 256
MAX_TILES = 8


def remove_colored_marks(image):
    _, saturation, value = image.convert("HSV").split()
    mask = ImageChops.multiply(
        saturation.point(lambda pixel: 255 if pixel >= 24 else 0),
        value.point(lambda pixel: 255 if pixel >= 60 else 0),
    )
    cleaned = image.copy()
    cleaned.paste("white", mask=mask)
    return cleaned


def line_overlap(first, second):
    ax0, ay0, ax1, ay1 = first["box"]
    bx0, by0, bx1, by1 = second["box"]
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - intersection
    return intersection / union if union else 0


def merge_lines(lines):
    unique = []
    for line in lines:
        duplicate = next((index for index, previous in enumerate(unique)
                          if line_overlap(line, previous) >= 0.5), None)
        if duplicate is None:
            unique.append(line)
        elif line["confidence"] > unique[duplicate]["confidence"]:
            unique[duplicate] = line

    rows = []
    for line in sorted(unique, key=lambda item: (item["box"][1], item["box"][0])):
        x0, y0, x1, y1 = line["box"]
        row = next((row for row in reversed(rows)
                    if min(y1, row["bottom"]) - max(y0, row["top"])
                    >= 0.5 * min(y1 - y0, row["bottom"] - row["top"])), None)
        if row is None:
            rows.append({"top": y0, "bottom": y1, "lines": [line]})
        else:
            row["lines"].append(line)
            row["top"] = min(row["top"], y0)
            row["bottom"] = max(row["bottom"], y1)
    return [{"text": line["text"], "confidence": line["confidence"]}
            for row in rows for line in sorted(row["lines"], key=lambda item: item["box"][0])]


def is_colored_line(image, box):
    region = image.crop(tuple(round(value) for value in box))
    _, saturation, value = region.convert("HSV").split()
    colored = ImageChops.multiply(
        saturation.point(lambda pixel: 255 if pixel >= 24 else 0),
        value.point(lambda pixel: 255 if pixel >= 60 else 0),
    )
    foreground = ImageOps.grayscale(region).point(lambda pixel: 255 if pixel <= 200 else 0)
    dark_pixels = foreground.histogram()[255]
    colored_pixels = ImageChops.multiply(colored, foreground).histogram()[255]
    return dark_pixels > 0 and colored_pixels / dark_pixels >= 0.65


def recognize_image(engine, image, directory, original=None):
    def regions():
        if original is not None:
            original_full = original.copy()
            original_full.thumbnail((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
            yield (original_full, 0, image.width / original_full.width,
                   image.height / original_full.height, 0, image.height, True)
            del original_full
        full = image.copy()
        full.thumbnail((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
        yield (full, 0, image.width / full.width, image.height / full.height, 0, image.height, False)
        del full
        tiled = image.copy()
        tiled.thumbnail((TILE_SIZE, TILE_SIZE + (MAX_TILES - 1) * (TILE_SIZE - TILE_OVERLAP)),
                        Image.Resampling.LANCZOS)
        if tiled.height > TILE_SIZE:
            step = TILE_SIZE - TILE_OVERLAP
            scale_x, scale_y = image.width / tiled.width, image.height / tiled.height
            for top in range(0, tiled.height, step):
                bottom = min(top + TILE_SIZE, tiled.height)
                lower = top + (TILE_OVERLAP / 2 if top else 0)
                upper = bottom - (TILE_OVERLAP / 2 if bottom < tiled.height else 0)
                yield (tiled.crop((0, top, tiled.width, bottom)), top * scale_y, scale_x,
                       scale_y, lower * scale_y, upper * scale_y, False)
                if bottom == tiled.height:
                    break

    lines = []
    for index, (region, offset, scale_x, scale_y, lower, upper, fallback) in enumerate(regions()):
        image_path = Path(directory) / f"region-{index}.png"
        region.save(image_path, format="PNG")
        for result in engine.predict(str(image_path)):
            texts, scores, polygons = result["rec_texts"], result["rec_scores"], result["rec_polys"]
            if not (len(texts) == len(scores) == len(polygons)):
                raise ValueError("OCR returned inconsistent text and position counts.")
            for text, confidence, polygon in zip(texts, scores, polygons):
                xs = [float(point[0]) * scale_x for point in polygon]
                ys = [float(point[1]) * scale_y + offset for point in polygon]
                if lower <= (min(ys) + max(ys)) / 2 < upper:
                    box = (min(xs), min(ys), max(xs), max(ys))
                    if not fallback or not is_colored_line(original, box):
                        lines.append({"text": text, "confidence": float(confidence), "box": box})
    return merge_lines(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove-colored-marks", action="store_true")
    args = parser.parse_args()
    image_data = sys.stdin.buffer.read()
    result_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")

    with tempfile.TemporaryDirectory(prefix="growingpeft-ocr-") as directory:
        image_path = Path(directory) / "image.png"
        image_path.write_bytes(image_data)
        try:
            with Image.open(image_path) as image:
                if image.width * image.height > 25_000_000:
                    raise SystemExit(42)
                prepared = ImageOps.exif_transpose(image).convert("RGB")
                original = prepared if args.remove_colored_marks else None
                if original is not None:
                    prepared = remove_colored_marks(original)
        except Image.DecompressionBombError:
            raise SystemExit(42)
        except (UnidentifiedImageError, OSError):
            raise SystemExit(43)
        from paddleocr import PaddleOCR

        engine = PaddleOCR(
            text_detection_model_name="PP-OCRv6_small_det",
            text_recognition_model_name="PP-OCRv6_small_rec",
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False, enable_mkldnn=False, cpu_threads=2,
            text_det_limit_side_len=2048, text_det_limit_type="max",
        )
        lines = recognize_image(engine, prepared, directory, original)
        with os.fdopen(result_fd, "w", encoding="utf-8") as output:
            json.dump({"text": "\n".join(line["text"] for line in lines), "lines": lines},
                      output, ensure_ascii=False)


if __name__ == "__main__":
    main()
