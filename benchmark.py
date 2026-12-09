"""benchmark.py — مقارنة النماذج على مستندات الاختبار (20%) + كل الرسومات.

    python benchmark.py                      # كل ما في models/*.joblib
    python benchmark.py --models nb_tfidf svm_tfidf
    python benchmark.py --fast               # 3 folds ونقاط أقل (أسرع بكثير)
    python benchmark.py --skip-search --skip-curve   # بدون التحليلات الثقيلة

المخرجات في output/benchmark/ :
  plots/  class_distribution, alpha_search, confusion_<model>, confusion_all_models,
          cross_validation, confidence, learning_curve, comparison  (PNG)
  data/   CSV لكل رسمة (البيانات الخام)
  results.csv, per_class.csv, predictions.csv, summary.json
"""
import argparse
import importlib
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

import config
from common import (get_split, list_models, load_dataset, load_meta, load_model,
                    predict_proba_table, select_training_docs, split_id)

PLOTS = config.BENCHMARK_DIR / "plots"
DATA = config.BENCHMARK_DIR / "data"
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ مساعدات
def trunc(texts, n):
    return [t[:n] for t in texts]


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=140)
    plt.close(fig)
    print(f"  🖼  plots/{name}")


def save_csv(df, name):
    df.to_csv(DATA / name, index=False)


def make_cv(y, folds):
    n = min(folds, int(pd.Series(y).value_counts().min()))
    if n < 2:
        return None
    return StratifiedKFold(n, shuffle=True, random_state=config.RANDOM_STATE)


def safe(title, fn, *a, **k):
    print(f"\n▶ {title}")
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ تعذّر ({type(e).__name__}: {e})")


def builders():
    nb = importlib.import_module("2_train_nb")
    sv = importlib.import_module("3_train_svm")
    return {"nb_tfidf": lambda mode: nb.build(),
            "svm_tfidf": lambda mode: sv.build(mode)}


def search_spec(name, mode, build):
    """(اسم المعامل، الشبكة، مصنع المصنّف، القيمة الحالية) أو None."""
    if name == "nb_tfidf":
        cur = build(mode).named_steps["clf"].alpha
        return ("alpha", [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
                lambda v, y: MultinomialNB(alpha=v), cur)
    if name == "svm_tfidf":
        cur = build(mode).named_steps["clf"].estimator.C
        cw = "balanced" if mode == "full" else None
        return ("C", [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
                lambda v, y: CalibratedClassifierCV(
                    LinearSVC(C=v, class_weight=cw), method="sigmoid",
                    cv=max(2, min(3, int(pd.Series(y).value_counts().min())))), cur)
    return None


# ------------------------------------------------------------------ 1) توزيع الكلاسات
def plot_class_distribution(df, test, subsets):
    labels = sorted(df["label"].unique())
    series = {"all docs": df, "test (20%)": test}
    series.update({f"train · {n}": s for n, s in subsets.items()})
    table = pd.DataFrame({k: v["label"].value_counts().reindex(labels, fill_value=0)
                          for k, v in series.items()})
    save_csv(table.reset_index().rename(columns={"index": "label"}), "class_distribution.csv")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    table.plot.bar(ax=ax, width=0.82, rot=20)
    for c in ax.containers:
        ax.bar_label(c, fontsize=7, padding=1)
    ax.set_ylabel("documents"); ax.set_title("Class distribution")
    save_fig(fig, "class_distribution.png")


# ------------------------------------------------------------------ 2) alpha / C search
def param_search(name, build, mode, spec, train, test, folds):
    pname, grid, factory, cur = spec
    X = np.array(trunc(train["text"], config.BENCH_MAX_CHARS), dtype=object)
    y = train["label"].to_numpy(dtype=object)
    Xte, yte = trunc(test["text"], config.BENCH_MAX_CHARS), test["label"].to_numpy(dtype=object)
    skf = make_cv(y, folds)
    feat = build(mode)[:-1]                    # الميزات فقط، تُحسب مرة لكل fold
    acc, f1 = {v: [] for v in grid}, {v: [] for v in grid}
    for tr, va in skf.split(X, y):
        f = clone(feat)
        Ftr = f.fit_transform(X[tr], y[tr]); Fva = f.transform(X[va])
        for v in grid:
            p = factory(v, y[tr]).fit(Ftr, y[tr]).predict(Fva)
            acc[v].append(accuracy_score(y[va], p))
            f1[v].append(f1_score(y[va], p, average="macro"))
    f = clone(feat)
    Ftr = f.fit_transform(X, y); Fte = f.transform(Xte)
    rows = []
    for v in grid:
        p = factory(v, y).fit(Ftr, y).predict(Fte)
        rows.append(dict(model=name, param=pname, value=v,
                         cv_acc_mean=np.mean(acc[v]), cv_acc_std=np.std(acc[v]),
                         cv_f1_mean=np.mean(f1[v]), test_acc=accuracy_score(yte, p),
                         test_f1=f1_score(yte, p, average="macro"), current=(v == cur)))
    res = pd.DataFrame(rows)
    best = res.loc[res["cv_acc_mean"].idxmax()]
    print(f"  {name}: أفضل {pname} حسب CV = {best['value']} "
          f"(cv_acc={best['cv_acc_mean']:.3f}) | الحالي = {cur}")
    return res


def plot_search(results):
    n = len(results)
    fig, axs = plt.subplots(1, n, figsize=(5.8 * n, 4.4), squeeze=False)
    for ax, res in zip(axs[0], results):
        name, pname = res["model"].iloc[0], res["param"].iloc[0]
        x = res["value"].values
        ax.plot(x, res["cv_acc_mean"], "o-", label="CV accuracy")
        ax.fill_between(x, res["cv_acc_mean"] - res["cv_acc_std"],
                        res["cv_acc_mean"] + res["cv_acc_std"], alpha=0.2)
        ax.plot(x, res["cv_f1_mean"], "s--", label="CV macro-F1")
        ax.plot(x, res["test_acc"], "^:", label="test accuracy")
        b = res.loc[res["cv_acc_mean"].idxmax()]
        ax.scatter([b["value"]], [b["cv_acc_mean"]], s=220, marker="*", c="gold",
                   edgecolors="k", zorder=5, label=f"best CV ({pname}={b['value']})")
        cur = res.loc[res["current"], "value"]
        if len(cur):
            ax.axvline(cur.iloc[0], color="gray", ls=":", label=f"current ({cur.iloc[0]})")
        ax.set_xscale("log"); ax.set_xlabel(pname); ax.set_ylabel("score")
        ax.set_title(f"{name}: {pname} search"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    save_fig(fig, "alpha_search.png")
    save_csv(pd.concat(results), "alpha_search.csv")


# ------------------------------------------------------------------ 3) confusion matrices
def _draw_cm(ax, M, labels, title, pct):
    ax.imshow(M, cmap="Blues", vmin=0, vmax=max(M.max(), 1e-9))
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            t = f"{M[i, j]:.0%}" if pct else f"{int(M[i, j])}"
            ax.text(j, i, t, ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)


def plot_confusions(cms, labels, accs):
    norm = {n: cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) for n, cm in cms.items()}
    for n, cm in cms.items():
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
        _draw_cm(axs[0], cm, labels, f"{n} — counts (acc {accs[n]:.1%})", False)
        _draw_cm(axs[1], norm[n], labels, f"{n} — row-normalised (recall)", True)
        save_fig(fig, f"confusion_{n}.png")
        save_csv(pd.DataFrame(cm, index=labels, columns=labels).reset_index()
                 .rename(columns={"index": "true"}), f"confusion_{n}.csv")
    fig, axs = plt.subplots(1, len(cms), figsize=(5.6 * len(cms), 4.8), squeeze=False)
    for ax, n in zip(axs[0], cms):
        _draw_cm(ax, norm[n], labels, f"{n} (acc {accs[n]:.1%})", True)
    save_fig(fig, "confusion_all_models.png")


# ------------------------------------------------------------------ 4) cross-validation
def plot_cv(cv_rows):
    df = pd.DataFrame(cv_rows)
    save_csv(df, "cross_validation.csv")
    names = list(df["model"].unique())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (col, title) in zip(axs, (("accuracy", "CV accuracy"), ("macro_f1", "CV macro-F1"))):
        for i, n in enumerate(names):
            v = df.loc[df["model"] == n, col].values
            ax.bar(i, v.mean(), yerr=v.std(), capsize=6, alpha=0.65, color=f"C{i}")
            ax.scatter(np.full(len(v), i) + np.linspace(-.15, .15, len(v)), v,
                       c="k", s=18, zorder=3)
            ax.text(i, 0.02, f"{v.mean():.3f}\n±{v.std():.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(names)), names); ax.set_ylim(0, 1.05)
        ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "cross_validation.png")


def run_cv(name, build, mode, train, folds):
    X = np.array(trunc(train["text"], config.BENCH_MAX_CHARS), dtype=object)
    y = train["label"].to_numpy(dtype=object)
    skf = make_cv(y, folds)
    r = cross_validate(build(mode), X, y, cv=skf, n_jobs=config.BENCH_N_JOBS,
                       scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"})
    rows = [dict(model=name, fold=i + 1, accuracy=a, macro_f1=f)
            for i, (a, f) in enumerate(zip(r["test_accuracy"], r["test_macro_f1"]))]
    print(f"  {name}: acc={np.mean(r['test_accuracy']):.3f}±{np.std(r['test_accuracy']):.3f}  "
          f"F1={np.mean(r['test_macro_f1']):.3f}")
    return rows


# ------------------------------------------------------------------ 5) confidence
def plot_confidence(info):
    n = len(info)
    fig, axs = plt.subplots(2, n, figsize=(5.4 * n, 7.6), squeeze=False)
    bins = np.linspace(0, 1, 21)
    cov_rows, doc_rows = [], []
    for j, (name, d) in enumerate(info.items()):
        conf, ok = d["conf"], d["pred"] == d["y"]
        ax = axs[0][j]
        ax.hist([conf[ok], conf[~ok]], bins=bins, stacked=True, color=["#2a9d8f", "#e63946"],
                label=[f"correct ({ok.sum()})", f"wrong ({(~ok).sum()})"])
        ax.set_title(f"{name}: confidence distribution\nmean conf {conf.mean():.2f}")
        ax.set_xlabel("max class probability"); ax.set_ylabel("test docs"); ax.legend(fontsize=8)
        ax = axs[1][j]
        ts = np.linspace(0, 0.95, 20)
        cov = [(conf >= t).mean() for t in ts]
        sel = [ok[conf >= t].mean() if (conf >= t).any() else np.nan for t in ts]
        ax.plot(ts, sel, "o-", label="accuracy of kept docs")
        ax.plot(ts, cov, "s--", label="coverage (kept fraction)")
        ax.set_xlabel("confidence threshold"); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
        ax.set_title(f"{name}: accuracy vs coverage"); ax.legend(fontsize=8)
        cov_rows += [dict(model=name, threshold=t, coverage=c, accuracy=s)
                     for t, c, s in zip(ts, cov, sel)]
        doc_rows += [dict(model=name, uid=u, true=t, pred=p, confidence=c, correct=o)
                     for u, t, p, c, o in zip(d["uid"], d["y"], d["pred"], conf, ok)]
    save_fig(fig, "confidence.png")
    save_csv(pd.DataFrame(cov_rows), "confidence_coverage.csv")
    save_csv(pd.DataFrame(doc_rows), "confidence_per_doc.csv")


# ------------------------------------------------------------------ 6) learning curve
def run_curve(name, build, mode, train, folds, points):
    X = np.array(trunc(train["text"], config.BENCH_MAX_CHARS), dtype=object)
    y = train["label"].to_numpy(dtype=object)
    sizes, tr_s, va_s = learning_curve(
        build(mode), X, y, cv=make_cv(y, folds), train_sizes=np.linspace(0.3, 1.0, points),
        scoring="accuracy", shuffle=True, random_state=config.RANDOM_STATE,
        n_jobs=config.BENCH_N_JOBS, error_score=np.nan)
    return pd.DataFrame(dict(model=name, n_train=sizes,
                             train_mean=np.nanmean(tr_s, 1), train_std=np.nanstd(tr_s, 1),
                             val_mean=np.nanmean(va_s, 1), val_std=np.nanstd(va_s, 1)))


def plot_curve(curves):
    fig, axs = plt.subplots(1, len(curves), figsize=(5.8 * len(curves), 4.4), squeeze=False)
    for ax, c in zip(axs[0], curves):
        for col, lab, colr in (("train", "training score", "C0"), ("val", "CV validation score", "C1")):
            ax.plot(c["n_train"], c[f"{col}_mean"], "o-", color=colr, label=lab)
            ax.fill_between(c["n_train"], c[f"{col}_mean"] - c[f"{col}_std"],
                            c[f"{col}_mean"] + c[f"{col}_std"], color=colr, alpha=0.2)
        ax.set_title(f"{c['model'].iloc[0]}: learning curve")
        ax.set_xlabel("training documents"); ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    save_fig(fig, "learning_curve.png")
    save_csv(pd.concat(curves), "learning_curve.csv")


# ------------------------------------------------------------------ 7) مقارنة عامة
def plot_comparison(res, per_class, labels):
    names = list(res["model"])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1.5, 1]})
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        v = res.loc[res["model"] == n, metrics].values[0]
        b = axs[0].bar(np.arange(3) + i * w, v, w, label=n, color=f"C{i}")
        axs[0].bar_label(b, fmt="%.3f", fontsize=7)
    axs[0].set_xticks(np.arange(3) + w * (len(names) - 1) / 2, metrics)
    axs[0].set_ylim(0, 1.1); axs[0].set_title("Overall metrics (test set)"); axs[0].legend(fontsize=8)
    pc = per_class.pivot(index="label", columns="model", values="f1-score").reindex(labels)
    pc[names].plot.bar(ax=axs[1], rot=20, width=0.8, color=[f"C{i}" for i in range(len(names))])
    axs[1].set_ylim(0, 1.1); axs[1].set_title("Per-class F1"); axs[1].legend(fontsize=8)
    b = axs[2].bar(names, res["ms_per_doc"], color=[f"C{i}" for i in range(len(names))])
    axs[2].bar_label(b, labels=[f"{m:.2f} ms\n{s:.2f} MB" for m, s in zip(res["ms_per_doc"], res["size_mb"])],
                     fontsize=8)
    axs[2].set_title("Inference time / model size"); axs[2].set_ylabel("ms per doc")
    axs[2].set_ylim(0, res["ms_per_doc"].max() * 1.35)
    save_fig(fig, "comparison.png")


def mcnemar(preds, y, names):
    from scipy.stats import binomtest
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = preds[names[i]] == y, preds[names[j]] == y
            only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
            p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            out.append(dict(a=names[i], b=names[j], only_a_correct=only_a,
                            only_b_correct=only_b, p_value=round(float(p), 4)))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="أسماء النماذج (افتراضياً الكل)")
    ap.add_argument("--fast", action="store_true", help="3 folds ونقاط أقل")
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--skip-curve", action="store_true")
    a = ap.parse_args()
    folds = 3 if a.fast else config.BENCH_CV_FOLDS
    points = 4 if a.fast else 6

    avail = list_models()
    names = a.models or list(avail)
    if not names:
        raise SystemExit("لا نماذج في models/ — شغّل 2_train_nb.py و 3_train_svm.py")
    PLOTS.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    train_all, test = get_split(df)
    sid = split_id(test)
    X, y = trunc(test["text"], config.MAX_CHARS_TRAIN), test["label"].to_numpy(dtype=object)
    labels = sorted(set(y))
    print(f"مستندات الاختبار: {len(test)}  (split {sid}) — النماذج: {', '.join(names)}")

    # ---- التقييم الأساسي على الاختبار
    rows, per_class, cms, accs, conf_info, preds = [], [], {}, {}, {}, {}
    out_pred = test[["uid", "label"]].rename(columns={"label": "true"})
    metas = {}
    for n in names:
        model, meta = load_model(n), load_meta(n)
        metas[n] = meta
        if meta.get("split_id") and meta["split_id"] != sid:
            print(f"⚠ {n}: دُرّب على تقسيم مختلف — قد يوجد تسرّب! أعد التدريب.")
        t0 = time.time()
        proba = predict_proba_table(model, X)
        dt = time.time() - t0
        pred = np.asarray(model.classes_)[proba.argmax(1)]
        preds[n], accs[n] = pred, accuracy_score(y, pred)
        rows.append(dict(model=n, mode=meta.get("mode", "?"), n_train=meta.get("n_train", "?"),
                         accuracy=accs[n], macro_f1=f1_score(y, pred, average="macro"),
                         weighted_f1=f1_score(y, pred, average="weighted"),
                         ms_per_doc=1000 * dt / len(X), size_mb=avail[n].stat().st_size / 1e6))
        rep = classification_report(y, pred, output_dict=True, zero_division=0)
        per_class += [dict(model=n, label=l, **{k: round(rep[l][k], 3) for k in
                      ("precision", "recall", "f1-score", "support")}) for l in labels]
        cms[n] = confusion_matrix(y, pred, labels=labels)
        conf_info[n] = dict(conf=proba.max(1), pred=pred, y=y, uid=test["uid"].values)
        out_pred[n] = pred
        print(f"\n===== {n} =====\n{classification_report(y, pred, zero_division=0)}")

    res, pc = pd.DataFrame(rows), pd.DataFrame(per_class)
    print("\n" + res.round(4).to_string(index=False))
    res.round(4).to_csv(config.BENCHMARK_DIR / "results.csv", index=False)
    pc.to_csv(config.BENCHMARK_DIR / "per_class.csv", index=False)
    out_pred.to_csv(config.BENCHMARK_DIR / "predictions.csv", index=False)
    mc = mcnemar(preds, y, names) if len(names) > 1 else []
    for m in mc:
        print(f"McNemar {m['a']} vs {m['b']}: {m['only_a_correct']}/{m['only_b_correct']} "
              f"p={m['p_value']}  ({'فرق معنوي' if m['p_value'] < 0.05 else 'لا فرق معنوي'})")

    # ---- الرسومات التي لا تحتاج إعادة تدريب
    bl = builders()
    subsets = {n: select_training_docs(train_all, metas[n].get("mode", config.TRAIN_MODE),
                                       metas[n].get("max_docs")) for n in names}
    print("\n=== الرسومات ===")
    safe("توزيع الكلاسات", plot_class_distribution, df, test, subsets)
    safe("Confusion matrices", plot_confusions, cms, labels, accs)
    safe("Confidence", plot_confidence, conf_info)
    safe("Comparison", plot_comparison, res, pc, labels)

    # ---- التحليلات الثقيلة (تعيد بناء النماذج: NB و SVM فقط)
    trainable = [n for n in names if n in bl]
    mode_of = lambda n: metas[n].get("mode", config.TRAIN_MODE)  # noqa: E731
    if not a.skip_search:
        def _search():
            out = []
            for n in trainable:
                spec = search_spec(n, mode_of(n), bl[n])
                if spec:
                    out.append(param_search(n, bl[n], mode_of(n), spec, subsets[n], test, folds))
            if out:
                plot_search(out)
            return out
        safe(f"Alpha / C search ({folds}-fold)", _search)
    if not a.skip_cv:
        def _cv():
            rows_ = [r for n in trainable for r in run_cv(n, bl[n], mode_of(n), subsets[n], folds)]
            if rows_:
                plot_cv(rows_)
        safe(f"Cross-validation ({folds}-fold)", _cv)
    if not a.skip_curve:
        def _curve():
            cs = [run_curve(n, bl[n], mode_of(n), subsets[n], folds, points) for n in trainable]
            if cs:
                plot_curve(cs)
        safe("Learning curve", _curve)

    (config.BENCHMARK_DIR / "summary.json").write_text(json.dumps(
        dict(split_id=sid, n_test=len(test), results=res.round(4).to_dict("records"),
             mcnemar=mc), ensure_ascii=False, indent=2), "utf-8")
    print(f"\n✅ الصور في {PLOTS}\n   البيانات الخام في {DATA}")


if __name__ == "__main__":
    main()
