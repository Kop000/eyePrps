#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Replace the remaining English labels in the Chinese Figure 1 result inset."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FINAL_MAIN_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score_final_main"
)
PPTX_PATH = FINAL_MAIN_DIR / "Figure1_schematic_zh.pptx"
PNG_PATH = FINAL_MAIN_DIR / "Figure1_schematic_zh.png"
FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


def centered_text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font: ImageFont.FreeTypeFont) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text((xy[0] - width / 2, xy[1] - height / 2 - box[1]), text, font=font, fill="black")


def vertical_label(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    probe = Image.new("RGBA", (10, 10), (255, 255, 255, 0))
    draw = ImageDraw.Draw(probe)
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0] + 12
    height = box[3] - box[1] + 12
    label = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label)
    label_draw.text((6 - box[0], 6 - box[1]), text, font=font, fill="black")
    return label.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)


def localize_inset(source: Image.Image) -> Image.Image:
    image = source.convert("RGBA")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT_PATH), 43)

    # Remove only the two English axis labels; tick labels and data are retained.
    draw.rectangle((0, 55, 105, 345), fill="white")
    draw.rectangle((440, 432, 1110, 524), fill="white")

    y_label = vertical_label("高熟练度概率", font)
    image.alpha_composite(y_label, (55 - y_label.width // 2, 210 - y_label.height // 2))
    centered_text(draw, (775, 474), "句子位置", font)
    return image.convert("RGB")


def replace_pptx_media(localized_inset: Image.Image) -> None:
    buffer = io.BytesIO()
    localized_inset.save(buffer, format="PNG", optimize=True)
    replacement = buffer.getvalue()
    temporary = PPTX_PATH.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(PPTX_PATH, "r") as source, zipfile.ZipFile(temporary, "w") as target:
        for item in source.infolist():
            payload = replacement if item.filename == "ppt/media/image3.png" else source.read(item.filename)
            target.writestr(item, payload)
    os.replace(temporary, PPTX_PATH)


def update_png(localized_inset: Image.Image) -> None:
    full = Image.open(PNG_PATH).convert("RGB")

    # The inset is inside a grouped PowerPoint object. These pixel coordinates
    # are the exact group transform mapped onto the 4435 x 3700 slide export.
    x, y, width, height = 211, 2696, 1824, 566
    inset = localized_inset.resize((width, height), Image.Resampling.LANCZOS)
    full.paste(inset, (x, y))
    full.save(PNG_PATH, format="PNG", optimize=True)


def main() -> None:
    if not FONT_PATH.exists():
        raise FileNotFoundError(FONT_PATH)
    with zipfile.ZipFile(PPTX_PATH, "r") as archive:
        source = Image.open(io.BytesIO(archive.read("ppt/media/image3.png"))).copy()
    localized = localize_inset(source)
    replace_pptx_media(localized)
    update_png(localized)
    print(PPTX_PATH)
    print(PNG_PATH)


if __name__ == "__main__":
    main()
