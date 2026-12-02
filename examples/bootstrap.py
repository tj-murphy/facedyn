"""Scores of out-of-fold predictions, with participant-level bootstrap CIs.

Why participants, not videos: each person gave six videos (three emotions,
two days), and videos from the same face are not independent. Resampling
whole people keeps that structure, so the intervals are not too narrow.

How (analysis_plan.md, section 4):
1. Within each CV repeat, every video has exactly one out-of-fold prediction.
2. Resample participants with replacement (2,000 times by default) and
   recompute every score on each resample.
3. The 95% CI is the 2.5th and 97.5th percentile of the resampled scores.
4. The reported value, lower and upper limits are each the median across
   the 10 repeats, so no single split decides the result.

The AUCs are computed with a fast rank formula (identical to sklearn's
roc_auc_score) because 2,000 resamples x 10 repeats would otherwise be slow.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _auc(is_positive, score):
    """Binary ROC AUC (Mann-Whitney), ties counted as half."""
    n_pos = is_positive.sum()
    n_neg = len(is_positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(score)
    return (ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def scores(y_true, proba, classes):
    """Every Q1 score for one set of predictions.

    - macro_auc: mean of the one-vs-rest AUCs (as sklearn's multi_class="ovr").
    - auc_<class>: that class against the other two.
    - auc_<a>_vs_<b>: on the videos of a and b only, scored by
      p(a) / (p(a) + p(b)); the same whichever class is called positive.
    - balanced_accuracy and kappa (Cohen's), from the most likely class.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    out = {}
    ovr = []
    for k, c in enumerate(classes):
        out[f"auc_{c}"] = _auc(y_true == c, proba[:, k])
        ovr.append(out[f"auc_{c}"])
    out["macro_auc"] = float(np.mean(ovr))
    for (i, a), (j, b) in combinations(enumerate(classes), 2):
        keep = (y_true == a) | (y_true == b)
        pa, pb = proba[keep, i], proba[keep, j]
        total = pa + pb
        ratio = np.divide(pa, total, out=np.full_like(pa, 0.5), where=total > 0)
        out[f"auc_{a}_vs_{b}"] = _auc(y_true[keep] == a, ratio)

    # Same tie rule as facedyn/sklearn predict: the first class in `classes`.
    y_pred_idx = proba.argmax(axis=1)
    y_true_idx = np.searchsorted(classes, y_true)
    n_k = len(classes)
    cm = np.bincount(y_true_idx * n_k + y_pred_idx, minlength=n_k * n_k).reshape(n_k, n_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / cm.sum(axis=1)
    out["balanced_accuracy"] = float(np.nanmean(recall))
    n = cm.sum()
    observed = np.trace(cm) / n
    expected = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / n**2
    out["kappa"] = float((observed - expected) / (1 - expected)) if expected < 1 else np.nan
    return out


def cluster_bootstrap(oof, classes, n_boot=2000, seed=2026, group_col="group", alpha=0.05):
    """Participant-bootstrap CIs for each repeat, then the median across repeats.

    Parameters
    ----------
    oof : pd.DataFrame
        Out-of-fold predictions as facedyn returns them: `repeat`, `y_true`,
        `group` and one `proba_<class>` column per class.
    classes : list
        Class labels, sorted (the order of the proba_ columns).

    Returns
    -------
    summary : pd.DataFrame
        One row per score: `estimate`, `ci_lower`, `ci_upper` (each the
        median across repeats), and `repeat_min` / `repeat_max` (the spread
        of the estimate across repeats).
    per_repeat : pd.DataFrame
        The estimate and CI of every score in every repeat.
    """
    classes = sorted(classes)
    proba_cols = [f"proba_{c}" for c in classes]
    rng = np.random.default_rng(seed)
    rows = []
    for repeat, part in oof.groupby("repeat"):
        y = part["y_true"].to_numpy()
        p = part[proba_cols].to_numpy()
        point = scores(y, p, classes)
        groups = part[group_col].to_numpy()
        ids = np.unique(groups)
        rows_of = [np.flatnonzero(groups == g) for g in ids]
        draws = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(ids), len(ids))
            idx = np.concatenate([rows_of[i] for i in pick])
            draws.append(scores(y[idx], p[idx], classes))
        draws = pd.DataFrame(draws)
        for name, value in point.items():
            lo, hi = np.nanpercentile(draws[name], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            rows.append({"repeat": repeat, "score": name, "estimate": value,
                         "ci_lower": lo, "ci_upper": hi})
    per_repeat = pd.DataFrame(rows)
    summary = per_repeat.groupby("score", sort=False).agg(
        estimate=("estimate", "median"),
        ci_lower=("ci_lower", "median"),
        ci_upper=("ci_upper", "median"),
        repeat_min=("estimate", "min"),
        repeat_max=("estimate", "max"),
    )
    return summary, per_repeat


def paired_difference(oof_a, oof_b, classes, score_names=("macro_auc",), n_boot=2000,
                      seed=2026, group_col="group", alpha=0.05):
    """Participant-bootstrap CI for the difference in a score, model A minus model B.

    Why paired: both models predicted the same videos on the same folds, so
    their errors are correlated. Resampling the *same* participants for both
    models and taking the difference within each resample uses that pairing.
    Two overlapping CIs can still hide a reliable difference, and two
    separate CIs cannot be compared by eye.

    As in cluster_bootstrap, each repeat gets its own estimate and CI, and the
    reported values are the medians across repeats. `p_le_0` is the share of
    resamples in which A did not beat B (median across repeats): a rough guide,
    not a formal test.

    Returns one row per score: estimate, ci_lower, ci_upper, p_le_0,
    repeat_min, repeat_max.
    """
    classes = sorted(classes)
    proba_cols = [f"proba_{c}" for c in classes]
    rng = np.random.default_rng(seed)
    rows = []
    for repeat, a in oof_a.groupby("repeat"):
        b = oof_b[oof_b["repeat"] == repeat].set_index("video").loc[a["video"]]
        if not (b[group_col].to_numpy() == a[group_col].to_numpy()).all():
            raise ValueError("The two models' predictions are not for the same videos.")
        y = a["y_true"].to_numpy()
        pa, pb = a[proba_cols].to_numpy(), b[proba_cols].to_numpy()
        point_a, point_b = scores(y, pa, classes), scores(y, pb, classes)
        groups = a[group_col].to_numpy()
        ids = np.unique(groups)
        rows_of = [np.flatnonzero(groups == g) for g in ids]
        draws = {s: [] for s in score_names}
        for _ in range(n_boot):
            pick = rng.integers(0, len(ids), len(ids))
            idx = np.concatenate([rows_of[i] for i in pick])
            sa, sb = scores(y[idx], pa[idx], classes), scores(y[idx], pb[idx], classes)
            for s in score_names:
                draws[s].append(sa[s] - sb[s])
        for s in score_names:
            d = np.asarray(draws[s])
            lo, hi = np.nanpercentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            rows.append({"repeat": repeat, "score": s, "estimate": point_a[s] - point_b[s],
                         "ci_lower": lo, "ci_upper": hi, "p_le_0": float(np.mean(d <= 0))})
    per_repeat = pd.DataFrame(rows)
    return per_repeat.groupby("score", sort=False).agg(
        estimate=("estimate", "median"),
        ci_lower=("ci_lower", "median"),
        ci_upper=("ci_upper", "median"),
        p_le_0=("p_le_0", "median"),
        repeat_min=("estimate", "min"),
        repeat_max=("estimate", "max"),
    )
