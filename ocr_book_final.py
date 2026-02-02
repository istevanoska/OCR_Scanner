import os
import re
import time
import base64
from io import BytesIO
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image, ImageOps, ImageFilter
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from openai import OpenAI


# -------------------------
# Helpers: sorting, cache
# -------------------------

def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def collect_images(folder: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    files = []
    for name in os.listdir(folder):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and os.path.splitext(name.lower())[1] in exts:
            files.append(p)
    files.sort(key=lambda p: natural_key(os.path.basename(p)))
    return files


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def cache_path(cache_dir: str, label: str, suffix: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", label)
    return os.path.join(cache_dir, f"{safe}.{suffix}.txt")


def load_cached(cache_dir: str, label: str, suffix: str) -> Optional[str]:
    p = cache_path(cache_dir, label, suffix)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None


def save_cached(cache_dir: str, label: str, suffix: str, text: str):
    p = cache_path(cache_dir, label, suffix)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")


# -------------------------
# XML-safe (fix docx crash)
# -------------------------

def strip_xml_invalid_chars(s: str) -> str:
    # Remove ASCII control chars except \t \n \r
    return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", s)


# -------------------------
# Corrections (rules file)
# -------------------------

def load_corrections(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if not path or not os.path.exists(path):
        return pairs
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            a, b = line.split("=", 1)
            a, b = a.strip(), b.strip()
            if a and b:
                pairs.append((a, b))
    return pairs


def apply_corrections(text: str, pairs: List[Tuple[str, str]]) -> str:
    if not pairs:
        return text
    for wrong, right in pairs:
        # whole-word replace
        pattern = r"\b" + re.escape(wrong) + r"\b"
        text = re.sub(pattern, right, text)
    return text


# -------------------------
# Image preprocessing
# -------------------------

def preprocess_image(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")

    rotate_deg = int(os.environ.get("OCR_ROTATE_DEG", "0"))
    if rotate_deg in (90, 180, 270):
        img = img.rotate(rotate_deg, expand=True)

    crop_pct = float(os.environ.get("OCR_CROP_PCT", "0.06"))
    if crop_pct > 0:
        w, h = img.size
        dx, dy = int(w * crop_pct), int(h * crop_pct)
        if w - 2 * dx > 50 and h - 2 * dy > 50:
            img = img.crop((dx, dy, w - dx, h - dy))

    img = ImageOps.autocontrast(img)
    img = img.filter(ImageFilter.SHARPEN)
    return img


def img_to_data_url(path: str, max_side: int, jpeg_quality: int) -> str:
    img = Image.open(path)
    img = preprocess_image(img)

    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# -------------------------
# Text normalization + heuristics
# -------------------------

def normalize_text(t: str) -> str:
    t = strip_xml_invalid_chars(t)
    t = re.sub(r"-\s*\n\s*", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def looks_bad(text: str) -> bool:
    if not text or len(text) < 40:
        return True

    weird = len(re.findall(r"[^\w\s\.\,\!\?\:\;\-\(\)„“\"'—…а-шА-ШќЌѓЃјЈљЉњЊџЏ]", text))
    if weird > 10:
        return True

    cyr = len(re.findall(r"[А-Яа-яЃѓЌќЉљЊњЏџЈј]", text))
    total_letters = len(re.findall(r"[A-Za-zА-Яа-яЃѓЌќЉљЊњЏџЈј]", text))
    if total_letters > 0 and (cyr / total_letters) < 0.7:
        return True

    return False


def collect_suspects(label: str, text: str) -> List[str]:
    suspects = []
    for line in text.splitlines():
        l = line.strip()
        if not l:
            continue

        weird = re.search(r"[^A-Za-zА-Яа-яЃѓЌќЉљЊњЏџЈј0-9\s\.\,\!\?\:\;\-\(\)„“\"'—…]", l)
        nonword = re.search(r"\b[А-Яа-яЃѓЌќЉљЊњЏџЈј]{9,}\b", l)

        if weird or nonword:
            suspects.append(f"[{label}] {l}")

        if "лекогор" in l or "соурт" in l or "човк" in l:
            suspects.append(f"[{label}] {l}")

    return suspects


# -------------------------
# OpenAI calls
# -------------------------

def ocr_with_retries(fn, *args, max_retries: int, base_delay: float):
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args)
        except Exception as e:
            last_err = e
            delay = base_delay * (2 ** (attempt - 1))
            print(f"⚠️ Грешка (обид {attempt}/{max_retries}). Чекам {delay:.1f}s...")
            time.sleep(delay)
    raise SystemExit(f"❌ Не успеав по {max_retries} обиди. Последна грешка: {last_err}")


def ocr_page(client: OpenAI, data_url: str, page_label: str) -> str:
    prompt = f"""
Транскрибирај го текстот од оваа фотографија од книга (страница: {page_label}).

Правила:
- Пиши го ТОЧНО текстот како што е (ист јазик, ист правопис).
- Задржи параграфи и нови редови каде што природно припаѓаат.
- Не измислувај. Ако нешто не се чита, остави „[нечитливо]“.
- Игнорирај декоративни елементи.
- Врати САМО текст.
""".strip()

    resp = client.responses.create(
        model=os.environ.get("OCR_MODEL", "gpt-4.1-mini"),
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_url},
            ],
        }],
    )
    out = getattr(resp, "output_text", None) or str(resp)
    return normalize_text(out)


def verify_with_image(client: OpenAI, data_url: str, ocr_text: str, page_label: str) -> str:
    prompt = f"""
Имаш фотографија од страница {page_label} и OCR текст (можеби со грешки).

Задача: спореди OCR текст со сликата и врати КОРИГИРАН, ТОЧЕН текст.

Правила (строго):
- НЕ додавај нови реченици и НЕ менувај значење.
- Поправај само OCR грешки (букви/зборови/интерпункција).
- Задржи параграфи и нови редови.
- Ако нешто не се чита, стави „[нечитливо]“.
- Врати САМО финален текст.
""".strip()

    resp = client.responses.create(
        model=os.environ.get("VERIFY_MODEL", os.environ.get("OCR_MODEL", "gpt-4.1-mini")),
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_url},
                {"type": "input_text", "text": "OCR текст (за корекција):\n" + ocr_text},
            ],
        }],
    )
    out = getattr(resp, "output_text", None) or str(resp)
    return normalize_text(out)


def lexical_repair(client: OpenAI, text: str, page_label: str) -> str:
    prompt = f"""
Ова е македонски литературен текст (страница {page_label}).

Задача: поправи само зборови што очигледно се OCR-искривени/непостоечки.
(пример: „лекогорепштина“, „соурта“, „човките“, чудни слогови итн.)

Правила (строго):
- НЕ прераскажувај и НЕ менувај стил/значење.
- НЕ додавај нов текст.
- Поправај само зборови што очигледно не се валидни зборови или се очигледно искривени.
- Ако не си сигурен, остави го како што е.
- Задржи параграфи и нови редови.
Врати САМО коригиран текст.
""".strip()

    resp = client.responses.create(
        model=os.environ.get("LEXICAL_MODEL", os.environ.get("VERIFY_MODEL", os.environ.get("OCR_MODEL", "gpt-4.1-mini"))),
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_text", "text": text},
            ],
        }],
    )
    out = getattr(resp, "output_text", None) or str(resp)
    return normalize_text(out)

# -------------------------
# DOCX formatting (book-like)
# -------------------------

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.section import WD_SECTION
from docx.enum.section import WD_ORIENT
from docx.shared import Inches


def set_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = p.add_run()
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')

    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = " PAGE "

    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')

    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')

    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def setup_book_style(doc: Document):

    font_name = os.environ.get("DOCX_FONT", "Times New Roman")
    font_size = int(os.environ.get("DOCX_FONT_SIZE", "11"))

    page_format = os.environ.get("DOCX_PAGE_FORMAT", "A5").strip().upper()

    margin_top_cm = float(os.environ.get("DOCX_MARGIN_TOP_CM", "2.0"))
    margin_bottom_cm = float(os.environ.get("DOCX_MARGIN_BOTTOM_CM", "2.0"))
    margin_inner_cm = float(os.environ.get("DOCX_MARGIN_INNER_CM", "2.5"))
    margin_outer_cm = float(os.environ.get("DOCX_MARGIN_OUTER_CM", "1.8"))

    first_line_indent_cm = float(os.environ.get("DOCX_FIRST_LINE_INDENT_CM", "0.7"))
    line_spacing = float(os.environ.get("DOCX_LINE_SPACING", "1.15"))
    space_before_pt = float(os.environ.get("DOCX_SPACE_BEFORE_PT", "0"))
    space_after_pt = float(os.environ.get("DOCX_SPACE_AFTER_PT", "0"))

    add_page_numbers = os.environ.get("DOCX_PAGE_NUMBERS", "1").strip() == "1"

    section = doc.sections[0]


    if page_format == "A4":
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
    else:
        section.page_width = Inches(5.83)
        section.page_height = Inches(8.27)

    orient = os.environ.get("DOCX_ORIENT", "PORTRAIT").strip().upper()
    if orient == "LANDSCAPE":
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width, section.page_height = section.page_height, section.page_width

    section.top_margin = Cm(margin_top_cm)
    section.bottom_margin = Cm(margin_bottom_cm)
    section.left_margin = Cm(margin_inner_cm)
    section.right_margin = Cm(margin_outer_cm)

    style = doc.styles["Normal"]
    style.font.name = font_name
    style.font.size = Pt(font_size)

    pf = style.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Cm(first_line_indent_cm)
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = line_spacing

    if add_page_numbers:
        set_page_number_footer(section)


def add_page_text(doc: Document, text: str, label: str = ""):
    text = strip_xml_invalid_chars(text)
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = strip_xml_invalid_chars(line)
        if line.strip() == "":
            doc.add_paragraph("")
        else:
            try:
                doc.add_paragraph(line)
            except ValueError:
                with open("docx_bad_lines.log", "a", encoding="utf-8") as f:
                    f.write(f"[{label}] line {line_no}: {repr(line)}\n")
                doc.add_paragraph("[НЕВАЛИДЕН ТЕКСТ ОТСТРАНЕТ - ВИДИ docx_bad_lines.log]")


def write_book_docx(out_path: str, pages: List[Tuple[str, str]]):
    doc = Document()
    setup_book_style(doc)

    for i, (label, text) in enumerate(pages):
        add_page_text(doc, text, label)
        if i != len(pages) - 1:
            doc.add_page_break()

    doc.save(out_path)


# -------------------------
# Main
# -------------------------

def main():
    folder = os.environ.get("OCR_IMAGES_FOLDER", "").strip() or "."
    output_docx = os.environ.get("OCR_OUTPUT_DOCX", "").strip() or "kniga_final.docx"

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Недостасува OPENAI_API_KEY.")

    max_side = int(os.environ.get("OCR_MAX_SIDE", "3000"))
    jpeg_quality = int(os.environ.get("OCR_JPEG_QUALITY", "92"))
    max_workers = int(os.environ.get("OCR_WORKERS", "2"))
    max_retries = int(os.environ.get("OCR_RETRIES", "4"))
    base_delay = float(os.environ.get("OCR_RETRY_DELAY", "1.5"))

    limit = int(os.environ.get("OCR_LIMIT", "0"))

    verify_mode = os.environ.get("VERIFY_MODE", "always").strip().lower()

    lexical_mode = os.environ.get("LEXICAL_MODE", "on").strip().lower()

    corrections_file = os.environ.get("CORRECTIONS_FILE", "corrections.txt").strip()

    cache_dir = os.environ.get("OCR_CACHE_DIR", ".ocr_cache_final").strip() or ".ocr_cache_final"
    ensure_dir(cache_dir)

    corrections = load_corrections(corrections_file)
    client = OpenAI(api_key=api_key)

    images = collect_images(folder)
    if not images:
        raise SystemExit(f"Не најдов слики во папката: {os.path.abspath(folder)}")

    if limit > 0:
        images = images[:limit]

    pages: List[Optional[Tuple[str, str]]] = [None] * len(images)
    suspects_out: List[str] = []

    def process_one(idx_path):
        idx, path = idx_path
        label = os.path.splitext(os.path.basename(path))[0] or f"{idx+1}"

        cached_final = load_cached(cache_dir, label, "final")
        if cached_final:
            final_text = cached_final
            return idx, label, final_text, "cache-final"

        data_url = img_to_data_url(path, max_side=max_side, jpeg_quality=jpeg_quality)

        cached_ocr = load_cached(cache_dir, label, "ocr")
        if cached_ocr:
            ocr_text = cached_ocr
            src = "cache-ocr"
        else:
            ocr_text = ocr_with_retries(
                ocr_page, client, data_url, label,
                max_retries=max_retries, base_delay=base_delay
            )
            save_cached(cache_dir, label, "ocr", ocr_text)
            src = "ocr"

        if verify_mode == "always":
            do_verify = True
        elif verify_mode == "off":
            do_verify = False
        else:
            do_verify = looks_bad(ocr_text)

        if do_verify:
            text = ocr_with_retries(
                verify_with_image, client, data_url, ocr_text, label,
                max_retries=max_retries, base_delay=base_delay
            )
            src = src + "+verify"
        else:
            text = ocr_text

        if lexical_mode == "on":
            text = ocr_with_retries(
                lexical_repair, client, text, label,
                max_retries=max_retries, base_delay=base_delay
            )
            src = src + "+lex"

        text = apply_corrections(text, corrections)
        text = normalize_text(text)

        save_cached(cache_dir, label, "final", text)
        return idx, label, text, src

    print(f"📁 Images folder: {os.path.abspath(folder)}")
    print(f"➡️ Output DOCX: {os.path.abspath(output_docx)}")
    print(f"🔢 OCR_LIMIT={limit if limit>0 else 'NO LIMIT'}")
    print(f"🔍 VERIFY_MODE={verify_mode} | LEXICAL_MODE={lexical_mode}")
    print(f"🖼️ OCR_MAX_SIDE={max_side}, JPEG_QUALITY={jpeg_quality}, ROTATE={os.environ.get('OCR_ROTATE_DEG','0')}, CROP={os.environ.get('OCR_CROP_PCT','0.06')}")
    print(f"💾 Cache dir: {os.path.abspath(cache_dir)}")
    if corrections:
        print(f"🛠 corrections: {corrections_file} ({len(corrections)} правила)")
    else:
        print(f"🛠 corrections: (none)  — можеш да креираш {corrections_file}")
    print("—")

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_one, (i, p)) for i, p in enumerate(images)]
        for fut in as_completed(futures):
            idx, label, text, how = fut.result()
            pages[idx] = (label, text)
            done += 1
            print(f"[{done}/{len(images)}]  {label} ({how})")
            suspects_out.extend(collect_suspects(label, text))

    final_pages: List[Tuple[str, str]] = [p for p in pages if p is not None]
    write_book_docx(output_docx, final_pages)

    if suspects_out:
        with open("suspects.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(dict.fromkeys(suspects_out)) + "\n")  # unique keep order
        print("Направив suspects.txt (сомнителни линии за брза проверка).")

    print(f"\nГотово! DOCX: {os.path.abspath(output_docx)}")


if __name__ == "__main__":
    main()
