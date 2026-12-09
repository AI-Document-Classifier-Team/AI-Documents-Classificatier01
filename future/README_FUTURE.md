# التطوير المستقبلي — إضافة نموذج Similar Sentence

## الفكرة
الآب و`benchmark.py` يكتشفان **كل** `models/*.joblib` تلقائياً، لذلك إضافة نموذج جديد =
تدريبه وحفظه في `models/` فقط، دون تعديل الآب أو البنشمارك.

## الخطوات
1. `pip install sentence-transformers` (يثبّت torch CPU، حوالي 1–2GB).
2. انسخ `future/train_embedding.py` إلى جذر المشروع ثم `python train_embedding.py`.
3. شغّل `python benchmark.py` — سيظهر `embed_lr` بجانب `nb_tfidf` و`svm_tfidf` على نفس 20% اختبار.
4. في الآب اختر النماذج المتعددة من الشريط الجانبي للمقارنة.

## شرط أي نموذج جديد (العقد)
- كائن sklearn-compatible (Pipeline) يستقبل **قائمة نصوص** ويوفّر `.predict()` و`.predict_proba()` و`.classes_`.
- يُحفظ بـ `common.save_model(model, name, meta)`، أو استعمل `train_and_report(...)` الذي يفعل ذلك مع التقسيم 80/20 ووضع التدريب (`full`/`balanced`).
- أي دالة مخصصة داخل النموذج يجب أن تكون في ملف قابل للاستيراد (مثل `common.py`) وإلا فشل `pickle` عند التحميل في الآب.

## أفكار لاحقة
- **تصنيف بالتشابه (kNN / prototype)**: احتفظ بتمثيلات مستندات التدريب وصنّف بأقرب جيران (cosine) — يسمح بإضافة مستندات جديدة دون إعادة تدريب، ويعرض "أقرب 3 مستندات" في الآب.
- **Fine-tune** نموذج `multilingual-e5-small` أو `LaBSE` إذا كبرت الداتاسيت.
- **Ensemble**: متوسط احتمالات NB + SVM + Embedding (`VotingClassifier` أو متوسط يدوي).
- **Active learning**: المستندات `_uncertain` في الآب تُراجَع يدوياً ثم تُضاف للداتاسيت.
- زيادة الداتاسيت (الآن ~50 مستنداً لكل تصنيف): أهم عامل لرفع الدقة؛ استعمل `--max-docs` لرسم منحنى التعلّم.
