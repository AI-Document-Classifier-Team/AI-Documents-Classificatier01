"""إعدادات المشروع المشتركة / Shared settings for every script."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- المسارات / Paths ----------
# مجلد الداتاسيت: يحتوي مجلدات فرعية، اسم كل مجلد = اسم التصنيف
# (administration, course, exam, internship, research)
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"
TEXTS_DIR = OUTPUT_DIR / "texts"          # texts/<label>/<file>.txt
CSV_PATH = OUTPUT_DIR / "dataset.csv"
SPLIT_PATH = OUTPUT_DIR / "split.csv"     # نفس التقسيم 80/20 يستعمله التدريب والبنشمارك
MODELS_DIR = BASE_DIR / "models"
BENCHMARK_DIR = OUTPUT_DIR / "benchmark"

# ---------- الاستخراج / Extraction ----------
OCR_LANGS = "ara+fra+eng"     # لغات tesseract (ما هو غير مثبت يُتجاهل تلقائياً)
MAX_PDF_PAGES = 40            # أقصى عدد صفحات تُقرأ من كل PDF
OCR_MAX_PAGES = 6             # أقصى عدد صفحات تُمرَّر على OCR للـ PDF الممسوح
OCR_DPI = 200
MIN_PAGE_CHARS = 40           # صفحة أقل من هذا = ممسوحة ضوئياً → OCR
MAX_CHARS_PER_DOC = 200_000
INCLUDE_TEXT_IN_CSV = True    # True: عمود text داخل CSV (إضافة إلى مسار ملف txt)

# ---------- التقسيم والتدريب / Split & training ----------
TEST_SIZE = 0.20              # 80% تدريب / 20% اختبار
RANDOM_STATE = 42
MIN_TEXT_LEN = 30             # المستندات الأقصر من هذا (بعد الاستخراج) تُستبعد

# TRAIN_MODE:
#   "balanced" -> نفس العدد من كل تصنيف (يُقصّ إلى أصغر تصنيف أو إلى MAX_TRAIN_DOCS)
#   "full"     -> كل بيانات التدريب كما هي
TRAIN_MODE = "balanced"
# MAX_TRAIN_DOCS: عدد المستندات الأقصى للتدريب (None = بلا حد).
#   مع "balanced" يُقسَّم بالتساوي على التصنيفات، ومع "full" يُؤخذ عيّنة طبقية.
MAX_TRAIN_DOCS = None
MAX_CHARS_TRAIN = 50_000      # قصّ النص الواحد أثناء التدريب لتوفير الذاكرة (i3 / 4GB)

# ---------- البنشمارك / Benchmark ----------
BENCH_MAX_CHARS = 20_000   # قصّ النص في التحليلات الثقيلة (CV, alpha search, learning curve) للسرعة
BENCH_CV_FOLDS = 5
BENCH_N_JOBS = 1           # 1 آمن لذاكرة 4GB؛ ارفعه إن كانت لديك ذاكرة أكبر
