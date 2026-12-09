"""التدريب 2: TF-IDF + CountVectorizer (CVM) + SVM  →  models/svm_tfidf.joblib + .pkl

الميزات = دمج ثلاثة تمثيلات:
  1) TF-IDF كلمات (1-2 gram)
  2) TF-IDF حروف (char_wb 2-5)  — يقاوم أخطاء OCR وتغيّر التصريف العربي
  3) CountVectorizer ثنائي (وجود/غياب الكلمة) مطبَّع
المصنّف: LinearSVC مع معايرة احتمالات (لنحصل على نسبة % لكل تصنيف).

    python 3_train_svm.py [--mode full|balanced] [--max-docs N]
"""
import argparse

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

import config
from common import normalize_text, train_and_report


def build(mode):
    feats = FeatureUnion([
        ("tfidf_word", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2),
                                       min_df=2, max_df=0.9, sublinear_tf=True,
                                       max_features=100_000)),
        ("tfidf_char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb",
                                       ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                       max_features=150_000)),
        ("cvm_binary", Pipeline([
            ("cv", CountVectorizer(preprocessor=normalize_text, binary=True,
                                   min_df=2, max_df=0.9, max_features=50_000)),
            ("norm", Normalizer()),
        ])),
    ])
    svm = LinearSVC(C=1.0, class_weight="balanced" if mode == "full" else None)
    return Pipeline([("features", feats),
                     ("clf", CalibratedClassifierCV(svm, method="sigmoid", cv=3))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "balanced"], default=config.TRAIN_MODE)
    ap.add_argument("--max-docs", type=int, default=None, help="0 = بلا حد")
    a = ap.parse_args()
    train_and_report(build(a.mode), "svm_tfidf", "TF-IDF + CountVectorizer + SVM", a.mode, a.max_docs)
