# مصنّف المستندات الجامعية (offline)

التصنيفات: administration · course · exam · internship · research

<img src="image_fd89e57a.jpg"  />
## التثبيت (Kali)
```bash
sudo apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-fra antiword libreoffice-writer
pip install -r requirements.txt
```
(`antiword`/`libreoffice` فقط لملفات `.doc`؛ tesseract للصور وPDF الممسوح.)

## تشغيل كل شيء بأمر واحد
```bash
python run_all.py                 # استخراج ← NB ← SVM ← benchmark
python run_all.py --force-extract # إعادة الاستخراج بعد تثبيت tesseract
python run_all.py --mode full --max-docs 100 --fast --app
```
إن فشلت خطوة يتوقف ويخبرك أيها. الملفات التي لم يُستخرج نصها تُسرد مع السبب في `output/extraction_problems.csv`.

## أو خطوة خطوة
ضع الداتاسيت في `dataset/<label>/...` (أو مرّر `--dataset`) ثم:
```bash
python 1_extract.py            # output/texts/<label>/*.txt  +  output/dataset.csv
python 2_train_nb.py           # models/nb_tfidf.joblib/.pkl      (TF-IDF + Naive Bayes)
python 3_train_svm.py          # models/svm_tfidf.joblib/.pkl     (TF-IDF + CVM + SVM)
python benchmark.py            # مقارنة + كل الرسومات → output/benchmark/plots و data
python benchmark.py --fast     # نسخة أسرع (3 folds)
streamlit run app.py           # الآب
```

## ضبط التدريب (config.py أو سطر الأوامر)
| المتغير | المعنى |
|---|---|
| `TRAIN_MODE = "balanced"` / `"full"` | بيانات متوازنة أو كاملة |
| `MAX_TRAIN_DOCS = None` / رقم | سقف عدد مستندات التدريب |
| `TEST_SIZE = 0.20` | نسبة الاختبار؛ التقسيم محفوظ في `output/split.csv` |

مثال: `python 3_train_svm.py --mode balanced --max-docs 100`
لإعادة التقسيم من الصفر احذف `output/split.csv` (ثم أعد تدريب النموذجين).

## المستقبل
`future/README_FUTURE.md` + `future/train_embedding.py` لإضافة نموذج similar-sentence.

## رسومات البنشمارك (output/benchmark/plots)
`class_distribution` · `alpha_search` (alpha لـ NB وC لـ SVM) · `confusion_<model>` و`confusion_all_models` ·
`cross_validation` · `confidence` · `learning_curve` · `comparison`.
البيانات الخام لكل رسمة CSV في `output/benchmark/data`، والمقارنة الإحصائية (McNemar) في `summary.json`.
خيارات: `--skip-search` `--skip-cv` `--skip-curve` `--models nb_tfidf svm_tfidf`.
ملاحظة: CV وalpha search وlearning curve تُنفَّذ على بيانات التدريب فقط (لا تلمس الاختبار)، وتعيد بناء NB وSVM؛ أما نموذج مستقبلي (مثل embedding) فيدخل في بقية الرسومات.
