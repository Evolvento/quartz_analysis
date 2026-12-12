from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = ROOT / "app"
OUT_DIR = ROOT / "Макеты_интерфейса"
ASSET_DIR = APP_ROOT / "storage" / "outputs" / "5f3ae387390c4834b7ee160b55de70e3"

W, H = 1920, 1080

COLORS = {
    "bg": "#f3f6f5",
    "panel": "#ffffff",
    "panel_soft": "#f8faf8",
    "canvas": "#edf1f2",
    "line": "#d8e0e7",
    "line_strong": "#c6d2dc",
    "ink": "#17202a",
    "muted": "#607080",
    "primary": "#176b87",
    "primary_dark": "#12566d",
    "primary_soft": "#e8f4f7",
    "accent": "#b86b2d",
    "accent_soft": "#fff4e7",
    "success": "#1f7a5b",
    "success_soft": "#e8f7ef",
    "danger": "#b91c1c",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path("C:/Windows/Fonts") / name
    if not path.exists():
        path = Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf")
    return ImageFont.truetype(str(path), size=size)


F = {
    "title": font(34, True),
    "h1": font(28, True),
    "h2": font(22, True),
    "h3": font(18, True),
    "body": font(16),
    "body_bold": font(16, True),
    "small": font(13),
    "small_bold": font(13, True),
    "tiny": font(11),
}


def rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def shadowed_round(
    image: Image.Image,
    box: tuple[int, int, int, int],
    fill: str,
    outline: str | None = None,
    radius: int = 16,
    shadow: bool = True,
) -> None:
    if shadow:
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(layer)
        sx1, sy1, sx2, sy2 = box
        sd.rounded_rectangle((sx1 + 0, sy1 + 12, sx2 + 0, sy2 + 12), radius, fill=(23, 32, 42, 24))
        layer = layer.filter(ImageFilter.GaussianBlur(18))
        image.alpha_composite(layer)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline or fill, width=1)


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, fill: str = "ink", f: ImageFont.FreeTypeFont | None = None) -> None:
    draw.text(xy, value, fill=COLORS.get(fill, fill), font=f or F["body"])


def centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    value: str,
    fill: str = "ink",
    f: ImageFont.FreeTypeFont | None = None,
) -> None:
    f = f or F["body"]
    bbox = draw.textbbox((0, 0), value, font=f)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x1, y1, x2, y2 = box
    draw.text((x1 + (x2 - x1 - w) / 2, y1 + (y2 - y1 - h) / 2 - 2), value, fill=COLORS.get(fill, fill), font=f)


def wrap_text(draw: ImageDraw.ImageDraw, value: str, width: int, f: ImageFont.FreeTypeFont) -> list[str]:
    words = value.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=f)[2] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def paragraph(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    value: str,
    width: int,
    fill: str = "muted",
    f: ImageFont.FreeTypeFont | None = None,
    line_gap: int = 7,
) -> int:
    f = f or F["body"]
    x, y = xy
    for line in wrap_text(draw, value, width, f):
        draw.text((x, y), line, fill=COLORS.get(fill, fill), font=f)
        y += f.size + line_gap
    return y


def button(
    image: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    active: bool = False,
    icon: str | None = None,
    align: str = "center",
) -> None:
    draw = ImageDraw.Draw(image)
    fill = COLORS["primary"] if active else COLORS["panel"]
    outline = COLORS["primary"] if active else COLORS["line_strong"]
    fg = COLORS["panel"] if active else COLORS["ink"]
    draw.rounded_rectangle(box, radius=8, fill=fill, outline=outline, width=1)
    x1, y1, x2, y2 = box
    if align == "left":
        x = x1 + 18
        if icon:
            draw.text((x, y1 + 14), icon, fill=fg, font=F["body_bold"])
            x += 30
        draw.text((x, y1 + 14), label, fill=fg, font=F["body_bold"])
    else:
        centered_text(draw, box, label, fg, F["body_bold"])


def field(image: Image.Image, x: int, y: int, w: int, label: str, value: str) -> int:
    draw = ImageDraw.Draw(image)
    text(draw, (x, y), label, "muted", F["small"])
    draw.rounded_rectangle((x, y + 24, x + w, y + 68), radius=8, fill=COLORS["panel"], outline=COLORS["line_strong"])
    text(draw, (x + 14, y + 36), value, "ink", F["body"])
    return y + 84


def card(image: Image.Image, box: tuple[int, int, int, int], title: str, subtitle: str = "") -> None:
    draw = ImageDraw.Draw(image)
    shadowed_round(image, box, COLORS["panel"], COLORS["line"], 12, shadow=True)
    x1, y1, x2, y2 = box
    text(draw, (x1 + 18, y1 + 16), title, "ink", F["h3"])
    if subtitle:
        paragraph(draw, (x1 + 18, y1 + 45), subtitle, x2 - x1 - 36, "muted", F["small"], 5)


def load_asset(name: str) -> Image.Image:
    path = ASSET_DIR / name
    if path.exists():
        return Image.open(path).convert("RGB")
    return synthetic_micrograph(900, 900)


def synthetic_micrograph(width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), "#d8d0c1")
    draw = ImageDraw.Draw(image)
    import random

    random.seed(7)
    for _ in range(220):
        x = random.randint(0, width)
        y = random.randint(0, height)
        r = random.randint(18, 58)
        color = random.choice(["#cfc6b5", "#bfb7a8", "#e1d7c6", "#aeb4ad", "#d6cbb8"])
        draw.ellipse((x - r, y - r, x + r, y + r), outline="#7f7f78", width=2, fill=color)
    return image.filter(ImageFilter.GaussianBlur(0.7))


def fit_paste(base: Image.Image, source: Image.Image, box: tuple[int, int, int, int], mode: str = "cover") -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    sw, sh = source.size
    if mode == "contain":
        scale = min(bw / sw, bh / sh)
    else:
        scale = max(bw / sw, bh / sh)
    nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
    resized = source.resize((nw, nh), Image.Resampling.LANCZOS)
    if mode == "cover":
        left = max(0, (nw - bw) // 2)
        top = max(0, (nh - bh) // 2)
        resized = resized.crop((left, top, left + bw, top + bh))
        base.paste(resized, (x1, y1))
    else:
        px = x1 + (bw - nw) // 2
        py = y1 + (bh - nh) // 2
        base.paste(resized, (px, py))


def image_panel(
    image: Image.Image,
    box: tuple[int, int, int, int],
    source: Image.Image,
    caption: str = "",
    mode: str = "contain",
) -> None:
    draw = ImageDraw.Draw(image)
    shadowed_round(image, box, COLORS["panel"], COLORS["line"], 12, shadow=True)
    x1, y1, x2, y2 = box
    inner = (x1 + 16, y1 + 16, x2 - 16, y2 - (54 if caption else 16))
    draw.rounded_rectangle(inner, radius=10, fill=COLORS["canvas"])
    clip = Image.new("RGBA", image.size, (0, 0, 0, 0))
    fit_source = source.copy()
    temp = Image.new("RGB", (inner[2] - inner[0], inner[3] - inner[1]), COLORS["canvas"])
    fit_paste(temp, fit_source, (0, 0, temp.size[0], temp.size[1]), mode)
    mask = Image.new("L", temp.size, 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, temp.size[0], temp.size[1]), radius=10, fill=255)
    image.paste(temp, (inner[0], inner[1]), mask)
    if caption:
        text(draw, (x1 + 18, y2 - 38), caption, "muted", F["small"])


def shell(active: str) -> Image.Image:
    image = Image.new("RGBA", (W, H), COLORS["bg"])
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 320, H), fill=COLORS["panel"], outline=COLORS["line"])
    text(draw, (34, 34), "Grain Analysis", "ink", F["title"])
    nav_y = 104
    for key, label, icon in [
        ("analysis", "Анализ", None),
        ("history", "История", None),
        ("dashboard", "Дашборд", None),
    ]:
        button(image, (32, nav_y, 288, nav_y + 56), label, active == key, icon, "left")
        nav_y += 68
    return image


def draw_sidebar_analysis(image: Image.Image, state: str = "ready") -> None:
    draw = ImageDraw.Draw(image)
    y = 338
    button(image, (32, y, 288, y + 52), "Загрузить данные", True, "+", "left")
    y += 66
    button(image, (32, y, 288, y + 52), "Настройки", False, None, "left")
    y += 76
    shadowed_round(image, (32, y, 288, y + 60), COLORS["panel_soft"], COLORS["line"], 8, shadow=False)
    text(draw, (48, y + 12), "Выбрано", "muted", F["small"])
    text(draw, (48, y + 32), "191-2_готово_1.jpg", "ink", F["small_bold"])
    y += 82
    y = field(image, 32, y, 256, "Длина линии, мкм", "100")
    y = field(image, 32, y, 256, "Месторождение", "Кузнечихинское")
    y = field(image, 32, y, 256, "Мин. экв. диаметр зерна, мкм", "5")
    shadowed_round(image, (32, y, 288, y + 60), COLORS["panel_soft"], COLORS["line"], 8, shadow=False)
    text(draw, (48, y + 12), "Линия", "muted", F["small"])
    text(draw, (48, y + 32), "323,9 px", "ink", F["small_bold"])
    y += 78
    button(image, (32, y, 232, y + 52), "Обработать", state == "active", None, "left")
    button(image, (244, y, 288, y + 52), "R", False)
    y += 88
    text(draw, (32, y), "Пошаговая обработка", "ink", F["h3"])
    y += 36
    for label in ["Обрезка ветвей", "Удаление трещин", "Достраивание", "Расчёт"]:
        if y + 42 > H - 24:
            break
        button(image, (32, y, 288, y + 42), label, False, None, "left")
        y += 52


def draw_details(image: Image.Image, result: bool = False) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((1560, 0, W, H), fill=COLORS["panel"], outline=COLORS["line"])
    text(draw, (1590, 36), "Характеристики", "ink", F["h2"])
    if not result:
        paragraph(draw, (1590, 70), "Результаты появятся после обработки изображения.", 280, "muted", F["body"])
        return
    y = 92
    for title, value in [
        ("Зёрен", "199"),
        ("Средний размер", "36,17 мкм"),
        ("Медиана", "32,48 мкм"),
        ("Мин / макс", "7,1 / 144,2 мкм"),
        ("Сегментов", "248 / 261"),
        ("Трещин удалено", "14"),
    ]:
        shadowed_round(image, (1590, y, 1888, y + 58), COLORS["panel_soft"], COLORS["line"], 8, shadow=False)
        text(draw, (1606, y + 10), title, "muted", F["small"])
        text(draw, (1606, y + 30), value, "ink", F["body_bold"])
        y += 70
    y += 10
    text(draw, (1590, y), "Классификация", "ink", F["h3"])
    y += 34
    for label, pct, color in [
        ("0,01-0,05 мм", 0.48, COLORS["primary"]),
        ("0,05-0,10 мм", 0.32, COLORS["success"]),
        ("0,10-0,25 мм", 0.15, COLORS["accent"]),
        ("> 0,25 мм", 0.05, "#8b5cf6"),
    ]:
        text(draw, (1590, y), label, "muted", F["small"])
        draw.rounded_rectangle((1590, y + 22, 1888, y + 36), radius=8, fill="#e2e8f0")
        draw.rounded_rectangle((1590, y + 22, 1590 + int(298 * pct), y + 36), radius=8, fill=color)
        text(draw, (1844, y - 1), f"{int(pct * 100)}%", "ink", F["small_bold"])
        y += 58


def screen_upload() -> Image.Image:
    image = shell("analysis")
    draw_sidebar_analysis(image)
    draw_details(image)
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Макет экрана загрузки данных", "ink", F["h1"])
    paragraph(draw, (360, 76), "Выбор типа входных данных: одиночное изображение, серия снимков или видео.", 660, "muted", F["body"])
    image_panel(image, (360, 132, 1528, 1038), load_asset("analysis_image.png"), "Предпросмотр кадра для калибровки масштаба", "contain")
    overlay = Image.new("RGBA", image.size, (15, 23, 42, 82))
    image.alpha_composite(overlay)
    shadowed_round(image, (570, 190, 1350, 870), COLORS["panel"], COLORS["line"], 18, shadow=True)
    text(draw, (610, 226), "Загрузить данные", "ink", F["h1"])
    paragraph(draw, (610, 268), "Макет диалога выбора источника для запуска анализа микроструктуры.", 660, "muted", F["body"])
    y = 330
    sections = [
        ("1. Одно фото", "Файл изображения микрошлифа для одиночного анализа.", "Выбрать изображение"),
        ("2. Несколько фото", "Серия снимков одной области с возможностью учета поворота шлифа.", "Выбрано 2 файла"),
        ("3. Видео", "Извлечение кадров из видеозаписи и обработка как серии изображений.", "Выбрать видео"),
    ]
    for index, (title, subtitle, action) in enumerate(sections):
        active = index == 1
        fill = "#fbfefe" if active else COLORS["panel"]
        outline = COLORS["primary"] if active else COLORS["line"]
        shadowed_round(image, (610, y, 1310, y + 130), fill, outline, 12, shadow=False)
        if active:
            draw.rectangle((610, y + 8, 616, y + 122), fill=COLORS["primary"])
        text(draw, (636, y + 22), title, "ink", F["h3"])
        paragraph(draw, (636, y + 52), subtitle, 420, "muted", F["small"], 5)
        button(image, (1090, y + 42, 1284, y + 86), action, active, None)
        y += 150
    button(image, (1110, 800, 1310, 850), "Готово", True)
    return image


def screen_analysis() -> Image.Image:
    image = shell("analysis")
    draw_sidebar_analysis(image, "active")
    draw_details(image)
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Макет экрана анализа изображения", "ink", F["h1"])
    paragraph(draw, (360, 76), "Пользователь задает масштабную линию, параметры образца и запускает обработку.", 780, "muted", F["body"])
    image_panel(image, (360, 132, 1528, 1038), load_asset("analysis_image.png"), "Исходное изображение и калибровочная линия", "contain")
    draw.line((808, 560, 1128, 462), fill=COLORS["accent"], width=7)
    draw.ellipse((796, 548, 820, 572), fill=COLORS["accent"])
    draw.ellipse((1116, 450, 1140, 474), fill=COLORS["accent"])
    shadowed_round(image, (886, 492, 1062, 538), COLORS["panel"], COLORS["line"], 8, shadow=True)
    centered_text(draw, (886, 492, 1062, 538), "100 мкм", "ink", F["body_bold"])
    shadowed_round(image, (1180, 162, 1494, 332), COLORS["panel"], COLORS["line"], 12, shadow=True)
    text(draw, (1204, 188), "Параметры запуска", "ink", F["h3"])
    for i, line in enumerate(["Месторождение: Кузнечихинское", "Режим: одно изображение", "Мин. диаметр: 5 мкм"]):
        text(draw, (1204, 228 + i * 30), line, "muted", F["body"])
    return image


def screen_results() -> Image.Image:
    image = shell("analysis")
    draw_sidebar_analysis(image)
    draw_details(image, True)
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Макет экрана просмотра результатов", "ink", F["h1"])
    paragraph(draw, (360, 76), "Последовательный просмотр артефактов: исходное изображение, маска, карта зерен и итоговые показатели.", 860, "muted", F["body"])
    shadowed_round(image, (360, 132, 700, 1038), COLORS["panel"], COLORS["line"], 12, shadow=True)
    text(draw, (388, 162), "Этапы анализа", "ink", F["h2"])
    steps = [
        ("1", "Калибровка масштаба", False),
        ("2", "Подготовленный фрагмент", False),
        ("3", "Первичная маска ECPN", False),
        ("4", "Достраивание границ", False),
        ("5", "Карта зерен", True),
        ("6", "Экспорт результатов", False),
    ]
    y = 218
    for num, label, active in steps:
        fill = COLORS["primary"] if active else COLORS["panel"]
        outline = COLORS["primary"] if active else COLORS["line_strong"]
        fg = COLORS["panel"] if active else COLORS["ink"]
        draw.rounded_rectangle((388, y, 672, y + 64), radius=10, fill=fill, outline=outline)
        draw.ellipse((408, y + 16, 440, y + 48), fill=COLORS["panel"] if active else COLORS["primary_soft"])
        centered_text(draw, (408, y + 16, 440, y + 48), num, COLORS["primary"] if active else COLORS["primary_dark"], F["small_bold"])
        text(draw, (454, y + 21), label, fg, F["body_bold"])
        y += 78
    image_panel(image, (728, 132, 1528, 860), load_asset("grain_map.png"), "Карта зерен: выбор области открывает характеристики справа", "contain")
    shadowed_round(image, (728, 884, 1528, 1038), COLORS["panel"], COLORS["line"], 12, shadow=True)
    text(draw, (756, 912), "Сводная таблица результата", "ink", F["h3"])
    headers = ["Класс", "Диапазон", "Количество", "Доля"]
    x = 756
    for h in headers:
        text(draw, (x, 950), h, "muted", F["small_bold"])
        x += 180
    rows = [("Пылеватый", "0,01-0,05 мм", "95", "47,7%"), ("Мелкий", "0,05-0,10 мм", "64", "32,1%")]
    y = 980
    for row in rows:
        x = 756
        for item in row:
            text(draw, (x, y), item, "ink", F["small"])
            x += 180
        y += 28
    return image


def screen_manual() -> Image.Image:
    image = shell("analysis")
    draw_sidebar_analysis(image)
    draw_details(image, True)
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Макет экрана ручного редактирования", "ink", F["h1"])
    paragraph(draw, (360, 76), "Объединение ошибочно разделенных областей с последующим пересчетом маски и характеристик.", 820, "muted", F["body"])
    image_panel(image, (360, 132, 1528, 1038), load_asset("grain_map.png"), "", "contain")
    overlay = Image.new("RGBA", image.size, (15, 23, 42, 60))
    image.alpha_composite(overlay)
    shadowed_round(image, (430, 150, 1490, 1010), COLORS["panel"], COLORS["line"], 18, shadow=True)
    text(draw, (470, 186), "Ручное объединение зерен", "ink", F["h2"])
    image_panel(image, (470, 238, 1160, 930), load_asset("grain_map.png"), "Карта зерен для выбора областей", "contain")
    for box in [(760, 430, 870, 540), (872, 442, 980, 552), (820, 555, 938, 668)]:
        draw.rounded_rectangle(box, radius=16, outline=COLORS["accent"], width=7)
    shadowed_round(image, (1190, 238, 1450, 930), COLORS["panel_soft"], COLORS["line"], 12, shadow=False)
    text(draw, (1218, 266), "Выбранные области", "ink", F["h3"])
    paragraph(draw, (1218, 302), "После выбора смежных зерен пользователь сохраняет объединение и получает обновленную карту.", 190, "muted", F["small"], 5)
    y = 390
    for item in ["#42", "#43", "#51"]:
        draw.rounded_rectangle((1218, y, 1282, y + 34), radius=17, fill=COLORS["primary_soft"], outline="#b7d8e1")
        centered_text(draw, (1218, y, 1282, y + 34), item, "primary_dark", F["small_bold"])
        y += 44
    button(image, (1218, 740, 1422, 790), "Показать исходное", False)
    button(image, (1218, 808, 1422, 858), "Объединить", True)
    return image


def screen_dashboard() -> Image.Image:
    image = shell("dashboard")
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Макет экрана дашборда", "ink", F["h1"])
    paragraph(draw, (360, 76), "Сводная аналитика по месторождениям, классам крупности и выполненным анализам.", 840, "muted", F["body"])
    shadowed_round(image, (360, 132, 1528, 1038), COLORS["panel"], COLORS["line"], 12, shadow=True)
    cards = [
        ("12", "выполненных анализов"),
        ("2 418", "измеренных зерен"),
        ("36,2 мкм", "средний размер"),
        ("0,05-0,10 мм", "преобладающий класс"),
    ]
    x = 392
    for value, label in cards:
        shadowed_round(image, (x, 170, x + 250, 290), COLORS["panel_soft"], COLORS["line"], 10, shadow=False)
        text(draw, (x + 20, 200), value, "ink", F["h1"])
        text(draw, (x + 20, 244), label, "muted", F["small"])
        x += 270
    text(draw, (392, 340), "Месторождения", "ink", F["h2"])
    y = 390
    deposits = [("Кузнечихинское", 0.95, "1 420"), ("Прибайкальское", 0.66, "690"), ("Учебный образец", 0.34, "308")]
    for label, frac, count in deposits:
        text(draw, (392, y), label, "ink", F["body_bold"])
        draw.rounded_rectangle((620, y + 4, 1190, y + 26), radius=11, fill="#e2e8f0")
        draw.rounded_rectangle((620, y + 4, 620 + int(570 * frac), y + 26), radius=11, fill=COLORS["success"])
        text(draw, (1210, y), count, "ink", F["body_bold"])
        y += 62
    text(draw, (392, 610), "Классы размеров", "ink", F["h2"])
    x0, y0 = 392, 670
    bars = [180, 320, 240, 110, 65]
    labels = ["0,01", "0,05", "0,10", "0,25", ">0,25"]
    for i, value in enumerate(bars):
        x = x0 + i * 116
        draw.rounded_rectangle((x, y0 + 260 - value, x + 66, y0 + 260), radius=8, fill=COLORS["primary"])
        text(draw, (x - 2, y0 + 278), labels[i], "muted", F["small"])
    draw.line((x0 - 12, y0 + 260, x0 + 580, y0 + 260), fill=COLORS["line_strong"], width=2)
    shadowed_round(image, (1040, 610, 1490, 948), COLORS["panel_soft"], COLORS["line"], 10, shadow=False)
    text(draw, (1070, 638), "Последние анализы", "ink", F["h2"])
    y = 690
    for dep, grains, mean in [("Кузнечихинское", "199 зерен", "36,2 мкм"), ("Кузнечихинское", "214 зерен", "34,7 мкм"), ("Прибайкальское", "175 зерен", "41,1 мкм")]:
        draw.rounded_rectangle((1070, y, 1460, y + 62), radius=8, fill=COLORS["panel"], outline=COLORS["line"])
        text(draw, (1088, y + 11), dep, "ink", F["body_bold"])
        text(draw, (1088, y + 35), f"{grains} · {mean}", "muted", F["small"])
        y += 78
    return image


def screen_history() -> Image.Image:
    image = shell("history")
    draw = ImageDraw.Draw(image)
    text(draw, (360, 36), "Дополнительный макет экрана истории анализов", "ink", F["h1"])
    paragraph(draw, (360, 76), "Поиск сохраненных запусков с фильтрами по дате и месторождениям.", 760, "muted", F["body"])
    shadowed_round(image, (360, 132, 1528, 1038), COLORS["panel"], COLORS["line"], 12, shadow=True)
    shadowed_round(image, (392, 170, 1494, 326), COLORS["panel_soft"], COLORS["line"], 10, shadow=False)
    field(image, 420, 198, 360, "Поиск", "191-2, run_id или файл")
    field(image, 810, 198, 200, "Дата от", "28.05.2026")
    field(image, 1040, 198, 200, "Дата до", "29.05.2026")
    field(image, 1270, 198, 190, "Месторождения", "2 выбрано")
    y = 372
    previews = [load_asset("grain_map.png"), load_asset("analysis_image.png"), load_asset("f14e61e169_ecpn_overlay.png")]
    for i in range(3):
        x = 392 + i * 366
        shadowed_round(image, (x, y, x + 334, y + 460), COLORS["panel"], COLORS["line"], 12, shadow=True)
        fit_paste(image, previews[i], (x, y, x + 334, y + 190), "cover")
        draw.rectangle((x, y + 182, x + 334, y + 190), fill=COLORS["panel"])
        text(draw, (x + 18, y + 218), "Кузнечихинское", "muted", F["small"])
        title = ["191-2_готово_1.jpg", "Серия 191-2, 2 фото", "Видео, 7 кадров"][i]
        paragraph(draw, (x + 18, y + 244), title, 290, "ink", F["body_bold"], 5)
        text(draw, (x + 18, y + 314), "28.05.2026, 17:35", "muted", F["small"])
        text(draw, (x + 18, y + 352), f"{199 - i * 24} зерен", "ink", F["body_bold"])
        text(draw, (x + 18, y + 382), f"{36.2 + i * 2.4:.1f} мкм", "muted", F["small"])
        button(image, (x + 176, y + 390, x + 306, y + 434), "XLSX", False)
    return image


def save_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    screens = [
        ("01_ekran_zagruzki_dannyh.png", screen_upload()),
        ("02_ekran_analiza_izobrazheniya.png", screen_analysis()),
        ("03_ekran_prosmotra_rezultatov.png", screen_results()),
        ("04_ekran_ruchnogo_redaktirovaniya.png", screen_manual()),
        ("05_ekran_dashborda.png", screen_dashboard()),
        ("06_ekran_istorii_analizov.png", screen_history()),
    ]
    for name, image in screens:
        image.convert("RGB").save(OUT_DIR / name, quality=95)
        print(OUT_DIR / name)


if __name__ == "__main__":
    save_all()
