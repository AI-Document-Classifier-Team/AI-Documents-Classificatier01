"""السكريبت 1: يستخرج نص كل مستند إلى ملف txt (داخل مجلد تصنيفه) ويولّد dataset.csv.

    python 1_extract.py                       # يقرأ ./dataset
    python 1_extract.py --dataset /path/to/datasets --workers 2
    python 1_extract.py --force               # إعادة استخراج كل شيء

الملفات الناجحة فقط تُعتبر "مخزّنة" (cache)؛ الفارغة والفاشلة يُعاد محاولتها تلقائياً.
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")       # tesseract: خيط واحد لكل عملية
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import pandas as pd

import config
from extractor import INSTALL_HINT, IMAGE_EXT, SUPPORTED_EXT, safe_extract, tesseract_status


def _work(args):
    warnings.filterwarnings("ignore")
    src, label, force = args
    src = Path(src)
    txt_path = config.TEXTS_DIR / label / (src.stem + ".txt")
    if txt_path.exists() and not force:
        cached = txt_path.read_text("utf-8", "ignore")
        if cached.strip():                            # فقط النص غير الفارغ يُعتبر ناجحاً/مخزّناً
            return src, label, txt_path, cached, "cached", ""
    text, method, err = safe_extract(src)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    if text.strip():
        txt_path.write_text(text, "utf-8")
        return src, label, txt_path, text, method, ""
    if txt_path.exists():
        txt_path.unlink()                             # لا نترك ملف txt فارغاً يُربك التشغيل التالي
    return src, label, txt_path, "", method, err or "no text found"


def preflight(jobs):
    ok, have, missing = tesseract_status()
    n_img = sum(Path(j[0]).suffix.lower() in IMAGE_EXT for j in jobs)
    if not ok:
        print("=" * 70)
        print(f"⚠ tesseract غير مثبّت: {n_img} صورة (+ أي PDF ممسوح) لن تُقرأ.")
        print(f"   ثبّته ثم أعد التشغيل:\n   {INSTALL_HINT}")
        print("=" * 70)
    elif missing:
        if os.name == "nt":
            hint = "شغّل install_windows.bat لإعادة تنزيل اللغات المطلوبة"
        else:
            hint = "sudo apt install " + " ".join(f"tesseract-ocr-{l}" for l in missing)
        print(f"⚠ لغات OCR ناقصة: {missing} — {hint}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(config.DATASET_DIR))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    root = Path(a.dataset)
    if not root.is_dir():
        sys.exit(f"مجلد الداتاسيت غير موجود: {root}")
    jobs = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(sub.rglob("*")):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXT:
                jobs.append((str(f), sub.name, a.force))
    if not jobs:
        sys.exit("لا توجد ملفات مدعومة. الهيكل المتوقع: dataset/<label>/<files>")
    print(f"{len(jobs)} ملف في {len({j[1] for j in jobs})} تصنيفات — workers={a.workers}")
    preflight(jobs)

    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (src, label, txt_path, text, method, err) in enumerate(ex.map(_work, jobs), 1):
            status = "ok" if text.strip() else ("failed" if method == "failed" else "empty")
            row = dict(filename=src.name, label=label, source_path=str(src),
                       txt_path=str(txt_path.relative_to(config.BASE_DIR)) if text.strip() else "",
                       ext=src.suffix.lower(), method=method, n_chars=len(text),
                       status=status, error=err)
            if config.INCLUDE_TEXT_IN_CSV:
                row["text"] = text
            rows.append(row)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(config.CSV_PATH, index=False, encoding="utf-8-sig")   # utf-8-sig ليفتح بالعربي في Excel

    bad = df[df["status"] != "ok"].drop(columns=[c for c in ("text",) if c in df.columns])
    bad.to_csv(config.OUTPUT_DIR / "extraction_problems.csv", index=False, encoding="utf-8-sig")
    print("\nملخص:")
    print(df.groupby(["label", "status"]).size().unstack(fill_value=0).to_string())
    if len(bad):
        print(f"\n⚠ {len(bad)} ملف بلا نص — القائمة والأسباب في output/extraction_problems.csv")
        print(bad["error"].replace("", "no text found").str[:60].value_counts().head(5).to_string())
    print(f"\nCSV: {config.CSV_PATH}\nTXT: {config.TEXTS_DIR}")


if __name__ == "__main__":
    main()
