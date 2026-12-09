"""دوال مشتركة: تنظيف النص، التقسيم 80/20، اختيار بيانات التدريب، حفظ/تحميل النماذج."""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_text(text: str) -> str:
    """تطبيع عربي/فرنسي/إنجليزي. يُستعمل داخل الـ vectorizer ويُحفظ مع النموذج."""
    text = unicodedata.normalize("NFKC", text or "")   # يحوّل أشكال العرض العربية لحروف عادية
    text = _URL.sub(" ", text)
    text = _TASHKEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.translate(_AR_DIGITS).lower()
    text = re.sub(r"\d+", " 0 ", text)                 # الأرقام الدقيقة (تواريخ/أكواد) ضجيج
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- البيانات
def load_dataset() -> pd.DataFrame:
    """يقرأ output/dataset.csv ويضمن وجود عمود text (من الـ CSV أو من ملفات txt)."""
    if not config.CSV_PATH.exists():
        raise SystemExit(f"{config.CSV_PATH} غير موجود — شغّل 1_extract.py أولاً.")
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig").fillna("")
    df = df[df["status"] == "ok"].copy()
    if "text" not in df.columns or (df["text"] == "").all():
        df["text"] = [
            (config.BASE_DIR / p).read_text("utf-8", "ignore") if p else ""
            for p in df["txt_path"]
        ]
    df = df[df["text"].str.len() >= config.MIN_TEXT_LEN].reset_index(drop=True)
    df["uid"] = df["label"] + "/" + df["filename"]
    counts = df["label"].value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise SystemExit("بيانات غير كافية بعد الاستخراج (يلزم ≥5 مستندات سليمة لكل تصنيف):\n"
                         + counts.to_string() + "\nراجع output/extraction_problems.csv وأصلح الاستخراج.")
    return df


def get_split(df: pd.DataFrame, force: bool = False):
    """تقسيم طبقي 80/20 يُحفظ في split.csv ويُعاد استعماله (نفس الاختبار لكل النماذج)."""
    from sklearn.model_selection import train_test_split
    if config.SPLIT_PATH.exists() and not force:
        sp = pd.read_csv(config.SPLIT_PATH)
        m = dict(zip(sp["uid"], sp["split"]))
        if set(df["uid"]) <= set(m):
            df = df.copy()
            df["split"] = df["uid"].map(m)
            return df[df.split == "train"].reset_index(drop=True), \
                   df[df.split == "test"].reset_index(drop=True)
    tr, te = train_test_split(df, test_size=config.TEST_SIZE, stratify=df["label"],
                              random_state=config.RANDOM_STATE)
    out = pd.concat([tr.assign(split="train"), te.assign(split="test")])[["uid", "split"]]
    config.SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.SPLIT_PATH, index=False)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def select_training_docs(train: pd.DataFrame, mode: str, max_docs: int | None) -> pd.DataFrame:
    """full | balanced  (+ سقف اختياري لعدد المستندات)."""
    seed = config.RANDOM_STATE
    labels = sorted(train["label"].unique())
    if mode == "balanced":
        per_class = int(train["label"].value_counts().min())
        if max_docs:
            per_class = min(per_class, max(1, max_docs // len(labels)))
        parts = [g.sample(per_class, random_state=seed) for _, g in train.groupby("label")]
        out = pd.concat(parts)
    elif mode == "full":
        out = train
        if max_docs and max_docs < len(train):
            frac = max_docs / len(train)
            out = pd.concat([g.sample(max(1, round(len(g) * frac)), random_state=seed)
                             for _, g in train.groupby("label")])
    else:
        raise ValueError("TRAIN_MODE يجب أن يكون 'full' أو 'balanced'")
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def split_id(test: pd.DataFrame) -> str:
    return hashlib.sha1("|".join(sorted(test["uid"])).encode()).hexdigest()[:12]


def truncate(texts) -> list[str]:
    return [t[: config.MAX_CHARS_TRAIN] for t in texts]


# ---------------------------------------------------------------- النماذج
def save_model(model, name: str, meta: dict) -> list[Path]:
    """يحفظ بصيغتين: .joblib و .pkl  + ملف meta.json."""
    import pickle
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    jl = config.MODELS_DIR / f"{name}.joblib"
    pk = config.MODELS_DIR / f"{name}.pkl"
    joblib.dump(model, jl, compress=3)
    with open(pk, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    mp = config.MODELS_DIR / f"{name}.meta.json"
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    return [jl, pk, mp]


def list_models() -> dict[str, Path]:
    """كل ما في models/*.joblib — نموذج جديد (مثل similar-sentence) يظهر تلقائياً."""
    return {p.stem: p for p in sorted(config.MODELS_DIR.glob("*.joblib"))}


def load_model(name_or_path):
    p = Path(name_or_path)
    if not p.exists():
        p = config.MODELS_DIR / f"{name_or_path}.joblib"
    return joblib.load(p)


def load_meta(name: str) -> dict:
    p = config.MODELS_DIR / f"{name}.meta.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


def predict_proba_table(model, texts) -> np.ndarray:
    """احتمالات (n_docs × n_classes) بترتيب model.classes_."""
    texts = list(texts)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)
    d = model.decision_function(texts)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train_and_report(model, name: str, description: str, mode=None, max_docs=None):
    """مسار التدريب المشترك بين 2_train_nb و 3_train_svm."""
    from sklearn.metrics import accuracy_score, f1_score
    mode = mode or config.TRAIN_MODE
    max_docs = config.MAX_TRAIN_DOCS if max_docs is None else (max_docs or None)

    df = load_dataset()
    train_all, test = get_split(df)
    train = select_training_docs(train_all, mode, max_docs)
    print(f"[{name}] mode={mode} max_docs={max_docs}  "
          f"train={len(train)} (من {len(train_all)})  test={len(test)}")
    print(train["label"].value_counts().to_string(), "\n")

    t0 = time.time()
    model.fit(truncate(train["text"]), train["label"])
    fit_s = time.time() - t0

    pred = model.predict(truncate(test["text"]))
    acc = accuracy_score(test["label"], pred)
    f1 = f1_score(test["label"], pred, average="macro")
    print(f"وقت التدريب {fit_s:.1f}s | test accuracy={acc:.3f} | macro-F1={f1:.3f}")

    meta = dict(name=name, description=description, mode=mode, max_docs=max_docs,
                n_train=len(train), n_test=len(test), classes=list(model.classes_),
                split_id=split_id(test), fit_seconds=round(fit_s, 2),
                quick_accuracy=round(acc, 4), quick_macro_f1=round(f1, 4))
    for p in save_model(model, name, meta):
        print("saved:", p)
