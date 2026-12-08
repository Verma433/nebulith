"""Render the Windows installer artwork from the Nebulith logo.

Usage: python scripts/installer_art.py
Writes the bitmaps into apps/desktop/src-tauri/installer.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
TAURI = ROOT / "apps" / "desktop" / "src-tauri"
LOGO = TAURI / "icons" / "source.png"
OUT = TAURI / "installer"
FONTS = Path("C:/Windows/Fonts")

TOP = (24, 20, 64)
BOTTOM = (76, 40, 170)
GLOW = (139, 92, 246)
WHITE = (255, 255, 255)
SCALE = 2


def font(name: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), round(size))


def gradient(size: tuple[int, int]) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for y in range(height):
        t = y / max(height - 1, 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(TOP, BOTTOM, strict=True))
        draw.line([(0, y), (width, y)], fill=color)
    return image


def glow(image: Image.Image, center: tuple[float, float], radius: float, strength: int) -> None:
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x, y = center
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(*GLOW, strength))
    layer = layer.filter(ImageFilter.GaussianBlur(radius / 2))
    image.paste(layer, (0, 0), layer)


def clear_of_text(x: float, y: float, width: int, height: int) -> bool:
    centered = 0.1 * width < x < 0.9 * width
    title = 0.08 * height < y < 0.64 * height
    footer = y > 0.84 * height
    return not (centered and (title or footer))


def stars(image: Image.Image, count: int, scale: float, seed: int) -> None:
    rng = random.Random(seed)  # noqa: S311 - decorative positions
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width, height = image.size
    for _ in range(count):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        if not clear_of_text(x, y, width, height):
            continue
        r = rng.choice((0.6, 0.8, 1.0, 1.3)) * scale
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(*WHITE, rng.randint(40, 140)))
    image.paste(layer, (0, 0), layer)


def logo(size: int) -> Image.Image:
    return Image.open(LOGO).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)


def shadowed_logo(image: Image.Image, size: int, center: tuple[float, float]) -> None:
    mark = logo(size)
    x, y = round(center[0] - size / 2), round(center[1] - size / 2)
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    alpha = mark.getchannel("A").point(lambda a: a * 0.45)
    shadow.paste((10, 6, 30, 255), (x, y + size // 14), alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(size / 10))
    image.paste(shadow, (0, 0), shadow)
    image.paste(mark, (x, y), mark)


def text(
    image: Image.Image,
    y: float,
    value: str,
    face: ImageFont.FreeTypeFont,
    opacity: int,
    *,
    spacing: float = 0,
) -> None:
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    widths = [draw.textlength(c, font=face) for c in value]
    total = sum(widths) + spacing * (len(value) - 1)
    x = (image.width - total) / 2
    for char, width in zip(value, widths, strict=True):
        draw.text((x, y), char, font=face, fill=(*WHITE, opacity))
        x += width + spacing
    image.paste(layer, (0, 0), layer)


def panel(width: int, height: int, detailed: bool) -> Image.Image:
    """Detailed panels are shown at their size; others are scaled, so small text is left out."""
    image = gradient((width, height)).convert("RGBA")
    s = width / 164
    top = 0.25 if detailed else 0.3
    glow(image, (width * 0.5, height * (top - 0.01)), 70 * s, 120)
    glow(image, (width * 0.15, height * 0.92), 60 * s, 60)
    stars(image, round(60 * s), s, seed=7)
    shadowed_logo(image, round(76 * s), (width / 2, height * top))
    text(image, height * (top + 0.18), "Nebulith", font("seguisb.ttf", 23 * s), 255)
    if detailed:
        tagline = font("segoeui.ttf", 9.5 * s)
        text(image, height * 0.52, "Train and fine-tune LLMs", tagline, 215)
        text(image, height * 0.52 + 15 * s, "on your own hardware", tagline, 215)
        small = font("segoeui.ttf", 7.5 * s)
        text(image, height - 44 * s, "Developed by Dharmendra Verma", small, 200)
        text(image, height - 32 * s, "@ Aerota Inc.", small, 200)
    else:
        text(
            image,
            height - 28 * s,
            "AEROTA INC.",
            font("seguisb.ttf", 8.5 * s),
            185,
            spacing=1.8 * s,
        )
    return image


def banner(width: int, height: int, scale: float) -> Image.Image:
    image = Image.new("RGBA", (width, height), (*WHITE, 255))
    size = round(height * 0.7)
    mark = logo(size)
    image.paste(mark, (width - size - round(10 * scale), (height - size) // 2), mark)
    return image


def wix_dialog() -> Image.Image:
    image = Image.new("RGBA", (493, 312), (*WHITE, 255))
    image.paste(panel(164, 312, detailed=True), (0, 0))
    return image


def save(image: Image.Image, name: str) -> None:
    image.convert("RGB").save(OUT / name)
    print(f"wrote {name} {image.width}x{image.height}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    save(panel(164 * SCALE, 314 * SCALE, detailed=False), "sidebar.bmp")
    save(banner(150 * SCALE, 57 * SCALE, SCALE), "header.bmp")
    save(banner(493, 58, 1), "wix-banner.bmp")
    save(wix_dialog(), "wix-dialog.bmp")


if __name__ == "__main__":
    main()
