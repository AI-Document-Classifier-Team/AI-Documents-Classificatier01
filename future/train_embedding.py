"""مستقبلاً: نموذج Similar Sentence (Sentence-Transformer + Logistic Regression).

انقل هذا الملف إلى جذر المشروع (بجانب config.py) ثم:
    pip install sentence-transformers          # يثبّت torch (CPU)
    python train_embedding.py

سيحفظ models/embed_lr.joblib + .pkl، ويظهر تلقائياً في app.py و benchmark.py
(لأن كليهما يقرأ كل models/*.joblib) دون تعديل أي ملف آخر.
"""
import argparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from common import train_and_report

# نموذج متعدد اللغات (عربي/فرنسي/إنجليزي) خفيف، يعمل على CPU
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_CHARS = 1000        # يُقسَّم المستند إلى مقاطع ثم يُؤخذ متوسط تمثيلاتها
MAX_CHUNKS = 8            # حدّ المقاطع لكل مستند (للسرعة على i3)


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """texts -> vectors.  النموذج الثقيل لا يُحفظ داخل pkl بل يُحمَّل عند أول استعمال."""

    def __init__(self, model_name=MODEL_NAME, chunk_chars=CHUNK_CHARS, max_chunks=MAX_CHUNKS):
        self.model_name, self.chunk_chars, self.max_chunks = model_name, chunk_chars, max_chunks

    def fit(self, X, y=None):
        return self

    def _st(self):
        if not hasattr(self, "_model") or self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_model"] = None
        return d

    def transform(self, X):
        st, out = self._st(), []
        for doc in X:
            chunks = [doc[i:i + self.chunk_chars]
                      for i in range(0, max(len(doc), 1), self.chunk_chars)][: self.max_chunks]
            emb = st.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
            v = emb.mean(axis=0)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.vstack(out)


def build():
    return Pipeline([("embed", SentenceEmbedder()),
                     ("clf", LogisticRegression(max_iter=2000, C=4.0))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "balanced"], default=config.TRAIN_MODE)
    ap.add_argument("--max-docs", type=int, default=None)
    a = ap.parse_args()
    train_and_report(build(), "embed_lr", "Sentence-Transformer + LogReg", a.mode, a.max_docs)
