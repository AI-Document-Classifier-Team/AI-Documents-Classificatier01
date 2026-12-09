"""تطبيق التصنيف (Streamlit):   streamlit run app.py
- ملف واحد (PDF/DOCX/DOC/ODT/صورة) أو نص مباشر → نسبة كل تصنيف
- مجلد على جهازك فيه مستندات مختلطة → تصنيف وترتيب تلقائي في مجلدات
"""
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from common import list_models, load_meta, load_model, predict_proba_table
from extractor import SUPPORTED_EXT, safe_extract

st.set_page_config(page_title="مصنّف المستندات", page_icon="🗂️", layout="wide")
st.markdown("""<style>
.rtl{direction:rtl;text-align:right;white-space:pre-wrap;font-size:15px;
     max-height:320px;overflow:auto;border:1px solid #8884;border-radius:8px;padding:10px}
.big{font-size:30px;font-weight:700}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="تحميل النموذج…")
def get_model(name):
    return load_model(name)


def classify(model, text):
    p = predict_proba_table(model, [text[: config.MAX_CHARS_TRAIN]])[0]
    return pd.Series(p, index=model.classes_).sort_values(ascending=False)


# ------------------------------------------------------------------ الشريط الجانبي
models = list_models()
if not models:
    st.error("لا توجد نماذج في مجلد models/ — شغّل 2_train_nb.py و 3_train_svm.py أولاً.")
    st.stop()

with st.sidebar:
    st.header("⚙️ الإعدادات")
    names = st.multiselect("النماذج", list(models), default=list(models)[:1],
                           help="اختر أكثر من نموذج للمقارنة؛ النتيجة النهائية للأول.")
    for n in names:
        m = load_meta(n)
        if m:
            st.caption(f"**{n}** — {m.get('description','')} | train={m.get('n_train')} "
                       f"({m.get('mode')}) | acc={m.get('quick_accuracy')}")
    threshold = st.slider("حدّ الثقة (أقل منه = غير مؤكد)", 0.0, 1.0, 0.40, 0.05)
if not names:
    st.info("اختر نموذجاً واحداً على الأقل من الشريط الجانبي.")
    st.stop()
loaded = {n: get_model(n) for n in names}
main_name = names[0]

tab1, tab2 = st.tabs(["📄 ملف / نص", "📁 مجلد كامل"])

# ------------------------------------------------------------------ تبويب 1
with tab1:
    c1, c2 = st.columns(2)
    up = c1.file_uploader("ارفع مستنداً أو صورة",
                          type=[e.lstrip(".") for e in sorted(SUPPORTED_EXT)])
    typed = c2.text_area("…أو الصق نصاً مباشرة", height=150)

    text, src = "", ""
    if up is not None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / up.name
            p.write_bytes(up.getvalue())
            with st.spinner("استخراج النص…"):
                text, method, err = safe_extract(p)
        src = f"{up.name} ({method})"
        if err:
            st.error(err)
        if up.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            c1.image(up.getvalue(), width=260)
    elif typed.strip():
        text, src = typed, "نص مباشر"

    if text.strip():
        st.subheader(f"النتيجة — {src}")
        results = {n: classify(m, text) for n, m in loaded.items()}
        top = results[main_name]
        conf = top.iloc[0]
        label = top.index[0] if conf >= threshold else "غير مؤكد ⚠️"
        st.markdown(f"<div class='big'>{label} "
                    f"<span style='font-size:18px;opacity:.7'>({conf:.1%})</span></div>",
                    unsafe_allow_html=True)
        cols = st.columns(len(results))
        for col, (n, s) in zip(cols, results.items()):
            col.markdown(f"**{n}**")
            col.dataframe(s.rename("probability").to_frame().style.format("{:.1%}"),
                          width="stretch")
            col.bar_chart(s)
        with st.expander("النص المستخرج"):
            st.markdown(f"<div class='rtl'>{text[:6000]}</div>", unsafe_allow_html=True)
    elif up is not None:
        st.warning("لم يُستخرج أي نص من الملف.")

# ------------------------------------------------------------------ تبويب 2
with tab2:
    st.write("أدخل مسار مجلد على جهازك فيه مستندات مختلطة؛ سيُصنَّف كل ملف ويُرتَّب.")
    folder = st.text_input("مسار المجلد المصدر", placeholder="/home/user/Documents/mixed")
    c1, c2, c3 = st.columns(3)
    out_dir = c1.text_input("مجلد الإخراج", value=str(config.OUTPUT_DIR / "sorted"))
    action = c2.radio("الإجراء", ["تقرير فقط", "نسخ", "نقل"], horizontal=True)
    recursive = c3.checkbox("البحث داخل المجلدات الفرعية", value=True)

    if st.button("▶ صنّف المجلد", type="primary"):
        src = Path(folder).expanduser()
        if not src.is_dir():
            st.error("المجلد غير موجود.")
            st.stop()
        it = src.rglob("*") if recursive else src.glob("*")
        files = [f for f in sorted(it) if f.is_file() and f.suffix.lower() in SUPPORTED_EXT]
        if not files:
            st.warning("لا توجد ملفات مدعومة.")
            st.stop()
        model = loaded[main_name]
        bar, rows = st.progress(0.0), []
        for i, f in enumerate(files, 1):
            text, method, err = safe_extract(f)
            if text.strip():
                s = classify(model, text)
                label, conf = (s.index[0], float(s.iloc[0]))
                row = {"file": str(f), "label": label if conf >= threshold else "_uncertain",
                       "confidence": round(conf, 4), "method": method,
                       **{f"p_{k}": round(float(v), 4) for k, v in s.items()}}
            else:
                row = {"file": str(f), "label": "_unreadable", "confidence": 0.0,
                       "method": method, "error": err}
            if action != "تقرير فقط":
                dest = Path(out_dir) / row["label"]
                dest.mkdir(parents=True, exist_ok=True)
                target, k = dest / f.name, 1
                while target.exists():
                    target = dest / f"{f.stem}_{k}{f.suffix}"
                    k += 1
                (shutil.copy2 if action == "نسخ" else shutil.move)(str(f), str(target))
                row["moved_to"] = str(target)
            rows.append(row)
            bar.progress(i / len(files), text=f"{i}/{len(files)} — {f.name}")
        df = pd.DataFrame(rows)
        st.success(f"تم تصنيف {len(df)} ملف.")
        st.bar_chart(df["label"].value_counts())
        st.dataframe(df, width="stretch")
        st.download_button("⬇ تحميل التقرير CSV",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           "classification_report.csv", "text/csv")
