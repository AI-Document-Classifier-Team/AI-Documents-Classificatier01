"""استخراج النص من PDF / DOCX / DOC / ODT / TXT / الصور (OCR)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import config

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_EXT = IMAGE_EXT | {".pdf", ".docx", ".doc", ".odt", ".txt", ".rtf"}

try:                       # PyMuPDF الحديث يُستورد باسم pymupdf (fitz قديم ويطبع تحذيراً)
    import pymupdf as fitz
except ImportError:        # pragma: no cover
    import fitz

_OCR_LANGS_CACHE: str | None = None
_TESSERACT_CONFIGURED = False


def _candidate_tesseract_paths() -> list[Path]:
    """مسارات Tesseract: نسخة المشروع أولاً، ثم TESSERACT_CMD، ثم PATH."""
    local = config.BASE_DIR / "tools" / "tesseract"
    names = ("tesseract.exe", "tesseract") if os.name == "nt" else ("tesseract", "tesseract.exe")
    candidates = [local / name for name in names]
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip().strip('"')
    if env_cmd:
        candidates.append(Path(env_cmd))
    found = shutil.which("tesseract")
    if found:
        candidates.append(Path(found))
    if os.name == "nt":
        candidates.extend([
            Path(os.environ.get("ProgramFiles", r"C:\\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
        ])
    result, seen = [], set()
    for p in candidates:
        p = p.expanduser()
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result


def configure_tesseract() -> Path | None:
    """يضبط pytesseract على النسخة المحلية، ويعيد مسار tesseract.exe إن وجد."""
    global _TESSERACT_CONFIGURED
    if _TESSERACT_CONFIGURED:
        for p in _candidate_tesseract_paths():
            if p.is_file():
                return p
        return None
    try:
        import pytesseract
        for p in _candidate_tesseract_paths():
            if p.is_file():
                pytesseract.pytesseract.tesseract_cmd = str(p)
                tessdata = p.parent / "tessdata"
                if tessdata.is_dir():
                    os.environ.setdefault("TESSDATA_PREFIX", str(tessdata))
                _TESSERACT_CONFIGURED = True
                return p
    except Exception:
        pass
    _TESSERACT_CONFIGURED = True
    return None


def install_hint() -> str:
    if os.name == "nt":
        return ("شغّل install_windows.bat لتثبيت Python وTesseract محليًا، "
                "أو ثبّت: winget install -e --id UB-Mannheim.TesseractOCR")
    return "sudo apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-fra tesseract-ocr-eng"


INSTALL_HINT = install_hint()


def tesseract_status():
    """(مثبّت؟، اللغات المثبتة، اللغات الناقصة من config.OCR_LANGS)."""
    try:
        import pytesseract
        configure_tesseract()
        have = set(pytesseract.get_languages(config=""))
    except Exception:
        return False, set(), config.OCR_LANGS.split("+")
    return True, have, [l for l in config.OCR_LANGS.split("+") if l not in have]


def _ocr_langs() -> str:
    """يُبقي فقط لغات tesseract المثبتة فعلاً."""
    global _OCR_LANGS_CACHE
    if _OCR_LANGS_CACHE is None:
        try:
            import pytesseract
            configure_tesseract()
            have = set(pytesseract.get_languages(config=""))
            want = [l for l in config.OCR_LANGS.split("+") if l in have]
            _OCR_LANGS_CACHE = "+".join(want) or "eng"
        except Exception:
            _OCR_LANGS_CACHE = "eng"
    return _OCR_LANGS_CACHE


def _ocr_image(img) -> str:
    import pytesseract
    configure_tesseract()
    ok, _, _ = tesseract_status() if _OCR_LANGS_CACHE is None else (True, None, None)
    if not ok:
        raise RuntimeError("tesseract غير مثبّت — نفّذ: " + INSTALL_HINT)
    img = img.convert("L")
    if max(img.size) > 3500:                      # صور ضخمة = OCR بطيء جداً
        img.thumbnail((3500, 3500))
    return pytesseract.image_to_string(img, lang=_ocr_langs())


def _from_image(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        return _ocr_image(im), "ocr"


def _from_pdf(path: Path):
    parts, ocr_pages, method, ocr_err = [], 0, "pdf-text", ""
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            if i >= config.MAX_PDF_PAGES:
                break
            txt = page.get_text("text") or ""
            if len(txt.strip()) < config.MIN_PAGE_CHARS and ocr_pages < config.OCR_MAX_PAGES:
                try:
                    from PIL import Image
                    import io
                    pix = page.get_pixmap(dpi=config.OCR_DPI)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    txt = _ocr_image(img)
                    ocr_pages += 1
                    method = "pdf-ocr" if method == "pdf-text" else method
                except Exception as ex:
                    ocr_err = f"{type(ex).__name__}: {ex}"
            parts.append(txt)
    text = "\n".join(parts)
    if not text.strip() and ocr_err:
        raise RuntimeError("PDF ممسوح ضوئياً وفشل OCR — " + ocr_err)
    return text, method


def _from_docx(path: Path):
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.append(" ".join(c.text for c in row.cells))
    return "\n".join(parts), "docx"


def _from_odt(path: Path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    parts = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("p", "h"):
            parts.append("".join(el.itertext()))
    return "\n".join(parts), "odt"


def _from_doc(path: Path):
    """.doc القديم: antiword إن وُجد، وإلا LibreOffice."""
    if shutil.which("antiword"):
        r = subprocess.run(["antiword", str(path)], capture_output=True, timeout=60)
        txt = r.stdout.decode("utf-8", "ignore")
        if txt.strip():
            return txt, "doc-antiword"
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([soffice, "--headless", "--convert-to", "txt:Text",
                            "--outdir", tmp, str(path)],
                           capture_output=True, timeout=120)
            out = Path(tmp) / (path.stem + ".txt")
            if out.exists():
                return out.read_text("utf-8", "ignore"), "doc-libreoffice"
    raise RuntimeError("لا antiword ولا libreoffice لقراءة .doc")


def _from_txt(path: Path):
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1256", "latin-1"):
        try:
            return raw.decode(enc), "txt"
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore"), "txt"


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()[: config.MAX_CHARS_PER_DOC]


def extract_text(path) -> tuple[str, str]:
    """يعيد (النص، الطريقة). يرفع استثناء إن فشل."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        txt, m = _from_image(path)
    elif ext == ".pdf":
        txt, m = _from_pdf(path)
    elif ext == ".docx":
        txt, m = _from_docx(path)
    elif ext == ".doc":
        txt, m = _from_doc(path)
    elif ext == ".odt":
        txt, m = _from_odt(path)
    elif ext in (".txt", ".rtf"):
        txt, m = _from_txt(path)
    else:
        raise ValueError(f"امتداد غير مدعوم: {ext}")
    return _clean(txt), m


def safe_extract(path) -> tuple[str, str, str]:
    """(text, method, error) — لا يرفع استثناءً أبداً."""
    try:
        t, m = extract_text(path)
        return t, m, ""
    except Exception as e:  # noqa: BLE001
        return "", "failed", f"{type(e).__name__}: {e}"
