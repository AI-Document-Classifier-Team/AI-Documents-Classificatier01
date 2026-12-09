"""التدريب 1: TF-IDF + Naive Bayes  →  models/nb_tfidf.joblib + models/nb_tfidf.pkl

    python 2_train_nb.py
    python 2_train_nb.py --mode full
    python 2_train_nb.py --mode balanced --max-docs 100
(القيم الافتراضية TRAIN_MODE / MAX_TRAIN_DOCS في config.py)
"""
import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import config
from common import normalize_text, train_and_report


def build():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2),
                                  min_df=2, max_df=0.9, sublinear_tf=True,
                                  max_features=150_000)),
        ("clf", MultinomialNB(alpha=0.05)),
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "balanced"], default=config.TRAIN_MODE)
    ap.add_argument("--max-docs", type=int, default=None, help="0 = بلا حد")
    a = ap.parse_args()
    train_and_report(build(), "nb_tfidf", "TF-IDF + Naive Bayes", a.mode, a.max_docs)
