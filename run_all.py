"""run_all.py — يشغّل المشروع كاملاً بالترتيب: استخراج ← NB ← SVM ← benchmark (← الآب).

    python run_all.py                       # كل الخطوات
    python run_all.py --dataset /path/to/datasets
    python run_all.py --mode full           # أو balanced (الافتراضي من config.py)
    python run_all.py --max-docs 100        # سقف مستندات التدريب
    python run_all.py --force-extract       # إعادة الاستخراج من الصفر
    python run_all.py --skip-extract        # استعمال output/dataset.csv الموجود
    python run_all.py --fast                # benchmark أسرع
    python run_all.py --skip-benchmark
    python run_all.py --app                 # يشغّل الآب في النهاية
"""
import argparse
import subprocess
import sys
import time

import config
from extractor import INSTALL_HINT, tesseract_status

PY = sys.executable


def run(title, cmd):
    print(f"\n{'=' * 70}\n▶ {title}\n  $ {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    dt = time.time() - t0
    if r.returncode != 0:
        sys.exit(f"\n✗ فشلت الخطوة «{title}» (رمز {r.returncode}) — صحّح الخطأ ثم أعد run_all.py")
    print(f"✓ {title} ({dt:.0f}s)")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(config.DATASET_DIR))
    ap.add_argument("--mode", choices=["full", "balanced"], default=config.TRAIN_MODE)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--app", action="store_true")
    a = ap.parse_args()

    ok, _, missing = tesseract_status()
    if not ok:
        print(f"⚠ tesseract غير مثبّت — الصور وPDF الممسوح لن تُقرأ.\n  {INSTALL_HINT}")
        if input("المتابعة بدون OCR؟ [y/N] ").strip().lower() != "y":
            sys.exit(1)

    timings = {}
    if not a.skip_extract:
        cmd = [PY, "1_extract.py", "--dataset", a.dataset]
        if a.workers:
            cmd += ["--workers", str(a.workers)]
        if a.force_extract:
            cmd.append("--force")
        timings["1 extract"] = run("استخراج النصوص + CSV", cmd)
    elif not config.CSV_PATH.exists():
        sys.exit(f"{config.CSV_PATH} غير موجود — لا تستعمل --skip-extract في أول مرة.")

    train_args = ["--mode", a.mode] + (["--max-docs", str(a.max_docs)] if a.max_docs else [])
    timings["2 NB"] = run("تدريب TF-IDF + Naive Bayes", [PY, "2_train_nb.py", *train_args])
    timings["3 SVM"] = run("تدريب TF-IDF + CVM + SVM", [PY, "3_train_svm.py", *train_args])
    if not a.skip_benchmark:
        timings["4 benchmark"] = run("البنشمارك والرسومات",
                                     [PY, "benchmark.py"] + (["--fast"] if a.fast else []))

    print("\n" + "=" * 70 + "\n✅ اكتمل العمل\n" + "\n".join(f"  {k:<12}{v:6.0f}s" for k, v in timings.items()))
    print(f"  النماذج : {config.MODELS_DIR}\n  النتائج : {config.BENCHMARK_DIR}")
    if a.app:
        run("الآب", [PY, "-m", "streamlit", "run", "app.py"])
    else:
        print("  لتشغيل الآب: streamlit run app.py")


if __name__ == "__main__":
    main()
