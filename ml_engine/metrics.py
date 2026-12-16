"""
Comprehensive Quantitative Evaluation, Uncertainty Calibration, Uplift OPE,
Fairness Parity, and Unit-Economics Benchmark Metrics.

Zero external dependencies — runs identically on Kaggle and in offline edge VMs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    n = len(y_true)
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, n)


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return 0.5 * (tpr + tnr)


def binary_classification_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1_pos = (2 * prec * rec) / max(1e-12, prec + rec)

    prec_neg = tn / max(1, tn + fn)
    rec_neg = tn / max(1, tn + fp)
    f1_neg = (2 * prec_neg * rec_neg) / max(1e-12, prec_neg + rec_neg)

    fpr = fp / max(1, fp + tn)
    return {
        "accuracy": round((tp + tn) / max(1, len(y_true)), 4),
        "balanced_accuracy": round(0.5 * (rec + rec_neg), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_pos": round(f1_pos, 4),
        "f1_macro": round(0.5 * (f1_pos + f1_neg), 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc": round(pr_auc_score(y_true, y_prob), 4),
        "brier_score": round(brier_score(y_true, y_prob), 5),
        "log_loss": round(log_loss(y_true, y_prob), 5),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC handling tied scores via average rank."""
    n = len(y_true)
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(n), key=lambda i: y_score[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and y_score[order[j + 1]] == y_score[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(ranks[idx] for idx in range(n) if y_true[idx] == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve_points(y_true: Sequence[int], y_score: Sequence[float], max_points: int = 40) -> List[Dict[str, float]]:
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]
    order = sorted(range(len(y_true)), key=lambda i: y_score[i], reverse=True)
    tp = 0
    fp = 0
    pts = [{"fpr": 0.0, "tpr": 0.0}]
    step = max(1, len(order) // max_points)
    for rank_idx, idx in enumerate(order, 1):
        if y_true[idx] == 1:
            tp += 1
        else:
            fp += 1
        if rank_idx % step == 0 or rank_idx == len(order):
            pts.append({"fpr": round(fp / n_neg, 4), "tpr": round(tp / n_pos, 4)})
    return pts


def pr_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0:
        return 0.0
    order = sorted(range(len(y_true)), key=lambda i: y_score[i], reverse=True)
    tp = 0
    fp = 0
    auc = 0.0
    prev_rec = 0.0
    for idx in order:
        if y_true[idx] == 1:
            tp += 1
            rec = tp / n_pos
            prec = tp / (tp + fp)
            auc += (rec - prev_rec) * prec
            prev_rec = rec
        else:
            fp += 1
    return auc


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(y_true, y_prob)) / max(1, len(y_true))


def log_loss(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    eps = 1e-7
    tot = 0.0
    for y, p in zip(y_true, y_prob):
        pc = max(eps, min(1.0 - eps, p))
        tot -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return tot / max(1, len(y_true))


def calibration_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Reliability Curve bins."""
    n = len(y_true)
    bins_true: List[List[int]] = [[] for _ in range(n_bins)]
    bins_prob: List[List[float]] = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, y_prob):
        bi = min(n_bins - 1, max(0, int(p * n_bins)))
        bins_true[bi].append(y)
        bins_prob[bi].append(p)

    ece = 0.0
    mce = 0.0
    reliability: List[Dict[str, Any]] = []
    for bi in range(n_bins):
        cnt = len(bins_true[bi])
        if cnt == 0:
            continue
        acc_b = sum(bins_true[bi]) / cnt
        conf_b = sum(bins_prob[bi]) / cnt
        gap = abs(acc_b - conf_b)
        ece += (cnt / max(1, n)) * gap
        mce = max(mce, gap)
        reliability.append({
            "bin": bi,
            "range": f"{bi / n_bins:.1f}-{(bi + 1) / n_bins:.1f}",
            "count": cnt,
            "mean_predicted_prob": round(conf_b, 4),
            "empirical_positive_rate": round(acc_b, 4),
            "calibration_gap": round(gap, 4),
        })
    return {
        "ece": round(ece, 5),
        "mce": round(mce, 5),
        "brier": round(brier_score(y_true, y_prob), 5),
        "reliability_bins": reliability,
    }


def selective_prediction_curve(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    coverages: Sequence[float] = (0.30, 0.50, 0.65, 0.80, 0.90, 1.00),
) -> List[Dict[str, float]]:
    """
    Evaluate confidence-score quality via Risk-Coverage / Selective Accuracy:
    sort predictions by confidence |p - 0.5| * 2 and check accuracy at each coverage level.
    """
    n = len(y_true)
    scored = sorted(
        [(abs(p - 0.5) * 2.0, 1 if p >= 0.5 else 0, y) for y, p in zip(y_true, y_prob)],
        key=lambda t: t[0],
        reverse=True,
    )
    out = []
    for cov in coverages:
        k = max(1, int(round(n * cov)))
        sub = scored[:k]
        acc = sum(1 for _, yp, yt in sub if yp == yt) / k
        min_conf = sub[-1][0]
        out.append({
            "coverage": round(cov, 2),
            "min_confidence": round(min_conf, 4),
            "selective_accuracy": round(acc, 4),
            "n_samples": k,
        })
    return out


def quadratic_weighted_kappa(y_true: Sequence[int], y_pred: Sequence[int], min_rating: int = 0, max_rating: int = 4) -> float:
    """Official PetFinder.my Adoption Prediction Quadratic Weighted Kappa (QWK)."""
    k = max_rating - min_rating + 1
    n = len(y_true)
    if n == 0:
        return 0.0
    O = [[0.0] * k for _ in range(k)]
    hist_t = [0.0] * k
    hist_p = [0.0] * k
    for yt, yp in zip(y_true, y_pred):
        it = max(0, min(k - 1, int(yt) - min_rating))
        ip = max(0, min(k - 1, int(yp) - min_rating))
        O[it][ip] += 1.0
        hist_t[it] += 1.0
        hist_p[ip] += 1.0

    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / float((k - 1) ** 2)
            e = (hist_t[i] * hist_p[j]) / float(n)
            num += w * O[i][j]
            den += w * e
    return 1.0 - (num / den) if den > 1e-12 else 0.0


def optimize_ordinal_thresholds(y_true: Sequence[int], y_cont: Sequence[float]) -> List[float]:
    """Coordinate search for QWK-optimal ordinal cutpoints mapping continuous scores -> {0,1,2,3,4}."""
    thresholds = [0.5, 1.5, 2.5, 3.5]

    def apply(th: List[float]) -> List[int]:
        out = []
        for v in y_cont:
            if v < th[0]:
                out.append(0)
            elif v < th[1]:
                out.append(1)
            elif v < th[2]:
                out.append(2)
            elif v < th[3]:
                out.append(3)
            else:
                out.append(4)
        return out

    best_qwk = quadratic_weighted_kappa(y_true, apply(thresholds))
    for step in (0.25, 0.10, 0.04):
        improved = True
        while improved:
            improved = False
            for ti in range(4):
                lo = (thresholds[ti - 1] + 0.05) if ti > 0 else -0.5
                hi = (thresholds[ti + 1] - 0.05) if ti < 3 else 4.5
                for delta in (-step, step):
                    cand = list(thresholds)
                    cand[ti] = max(lo, min(hi, cand[ti] + delta))
                    q = quadratic_weighted_kappa(y_true, apply(cand))
                    if q > best_qwk + 1e-6:
                        best_qwk = q
                        thresholds = cand
                        improved = True
    return [round(t, 4) for t in thresholds]


def apply_ordinal_thresholds(y_cont: Sequence[float], thresholds: Sequence[float]) -> List[int]:
    out = []
    for v in y_cont:
        if v < thresholds[0]:
            out.append(0)
        elif v < thresholds[1]:
            out.append(1)
        elif v < thresholds[2]:
            out.append(2)
        elif v < thresholds[3]:
            out.append(3)
        else:
            out.append(4)
    return out


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    n = max(1, len(y_true))
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    mean_y = sum(y_true) / n
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "rmse": round(math.sqrt(mse), 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "spearman_rho": round(spearman_corr(y_true, y_pred), 4),
    }


def _rank_list(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    rx = _rank_list(x)
    ry = _rank_list(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx * dy > 1e-12 else 0.0


def split_conformal_quantile(residuals: Sequence[float], alpha: float = 0.10) -> float:
    """Finite-sample valid split conformal quantile q_{1-alpha}."""
    s = sorted(abs(r) for r in residuals)
    n = len(s)
    if n == 0:
        return 0.0
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
    return float(s[idx])


def qini_and_uplift_metrics(
    treatment: Sequence[int],
    outcome: Sequence[float],
    pred_uplift: Sequence[float],
) -> Dict[str, Any]:
    """
    Evaluate causal fundraising uplift ranking via Qini curve, Qini AUC, and Uplift@K.
    """
    n = len(treatment)
    order = sorted(range(n), key=lambda i: pred_uplift[i], reverse=True)
    tot_t = sum(1 for t in treatment if t == 1)
    tot_c = n - tot_t
    if tot_t == 0 or tot_c == 0:
        return {"qini_auc": 0.0, "uplift_at_20pct": 0.0, "uplift_at_50pct": 0.0, "curve": []}

    cum_yt = 0.0
    cum_yc = 0.0
    cum_nt = 0
    cum_nc = 0
    curve_pts: List[Dict[str, float]] = [{"frac": 0.0, "inc_gain": 0.0, "random_gain": 0.0}]

    tot_yt = sum(y for t, y in zip(treatment, outcome) if t == 1)
    tot_yc = sum(y for t, y in zip(treatment, outcome) if t == 0)
    overall_gain = tot_yt - tot_yc * (tot_t / tot_c)

    qini_area = 0.0
    rand_area = 0.0
    prev_f = 0.0
    prev_g = 0.0
    prev_r = 0.0
    uplift_20 = 0.0
    uplift_50 = 0.0

    step = max(1, n // 20)
    for k, idx in enumerate(order, 1):
        if treatment[idx] == 1:
            cum_nt += 1
            cum_yt += outcome[idx]
        else:
            cum_nc += 1
            cum_yc += outcome[idx]
        frac = k / n
        gain = cum_yt - (cum_yc * (cum_nt / max(1, cum_nc))) if cum_nc > 0 else cum_yt
        rand_g = overall_gain * frac
        qini_area += 0.5 * (gain + prev_g) * (frac - prev_f)
        rand_area += 0.5 * (rand_g + prev_r) * (frac - prev_f)
        prev_f, prev_g, prev_r = frac, gain, rand_g

        if k == int(round(n * 0.20)):
            uplift_20 = (cum_yt / max(1, cum_nt)) - (cum_yc / max(1, cum_nc))
        if k == int(round(n * 0.50)):
            uplift_50 = (cum_yt / max(1, cum_nt)) - (cum_yc / max(1, cum_nc))
        if k % step == 0 or k == n:
            curve_pts.append({
                "frac": round(frac, 3),
                "inc_gain": round(gain, 2),
                "random_gain": round(rand_g, 2),
            })

    # Normalized Qini coefficient (area above random baseline normalized by scale)
    qini_coeff = (qini_area - rand_area) / max(1e-6, abs(overall_gain) * 0.5)
    return {
        "qini_area": round(qini_area, 2),
        "random_area": round(rand_area, 2),
        "qini_coefficient": round(qini_coeff, 4),
        "overall_incremental_rm": round(overall_gain, 2),
        "uplift_at_20pct_rm_per_user": round(uplift_20, 4),
        "uplift_at_50pct_rm_per_user": round(uplift_50, 4),
        "curve": curve_pts,
    }


def subgroup_fairness_audit(
    pets: Sequence[Dict[str, Any]],
    y_true: Sequence[int],
    y_prob: Sequence[float],
) -> Dict[str, Any]:
    """Audit ROC-AUC, Calibration ECE, and Accuracy parity across key animal welfare subgroups."""
    groups: Dict[str, List[int]] = {
        "Species: Dogs": [],
        "Species: Cats": [],
        "Age: Puppy/Kitten (<=6m)": [],
        "Age: Adult (7-59m)": [],
        "Age: Senior (>=60m)": [],
        "Coat: Solid Black (Black-Pet Bias)": [],
        "Coat: Non-Black": [],
        "Region: Klang Valley (Selangor/KL)": [],
        "Region: Other Malaysian States": [],
        "Health: Healthy": [],
        "Health: Injured / Medical Need": [],
    }
    for i, p in enumerate(pets):
        groups["Species: Dogs" if p["Type"] == 1 else "Species: Cats"].append(i)
        if p["Age"] <= 6:
            groups["Age: Puppy/Kitten (<=6m)"].append(i)
        elif p["Age"] >= 60:
            groups["Age: Senior (>=60m)"].append(i)
        else:
            groups["Age: Adult (7-59m)"].append(i)
        if p["Color1"] == 1 and p["Color2"] == 0:
            groups["Coat: Solid Black (Black-Pet Bias)"].append(i)
        else:
            groups["Coat: Non-Black"].append(i)
        if p["State"] in (41326, 41401):
            groups["Region: Klang Valley (Selangor/KL)"].append(i)
        else:
            groups["Region: Other Malaysian States"].append(i)
        if p["Health"] == 1:
            groups["Health: Healthy"].append(i)
        else:
            groups["Health: Injured / Medical Need"].append(i)

    results = {}
    aucs = []
    eces = []
    for gname, idxs in groups.items():
        if len(idxs) < 20:
            continue
        yt = [y_true[i] for i in idxs]
        yp = [y_prob[i] for i in idxs]
        m = binary_classification_metrics(yt, yp)
        cal = calibration_metrics(yt, yp, n_bins=8)
        results[gname] = {
            "count": len(idxs),
            "long_stay_rate": round(sum(yt) / len(yt), 4),
            "roc_auc": m["roc_auc"],
            "accuracy": m["accuracy"],
            "ece": cal["ece"],
            "brier": cal["brier"],
        }
        aucs.append(m["roc_auc"])
        eces.append(cal["ece"])

    return {
        "subgroups": results,
        "max_auc_gap": round(max(aucs) - min(aucs), 4) if aucs else 0.0,
        "max_ece_gap": round(max(eces) - min(eces), 4) if eces else 0.0,
    }
