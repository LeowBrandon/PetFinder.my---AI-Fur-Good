"""
Fast Zero-Dependency Machine Learning Core for PawPulse AI.

Implements production-grade, JSON-exportable models with identical inference behavior
in Python (FastAPI / Kaggle) and JavaScript (client-side browser engine):
  1. RegularizedLinearModel (L2 Logistic Regression / Ridge Regression)
  2. HistGBDT (LightGBM-style 2nd-order Newton-Raphson Histogram-Binned GBDT)
  3. BaggedTreeForest (Random Forest baseline for honest benchmark comparison)
  4. PlattCalibrator + IsotonicPAVCalibrator (monotonic probability calibration)
  5. GroupKFold splitter (prevents RescuerID leakage across folds)
  6. Tree-path local feature contribution explainer (lightweight SHAP approximation)
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def sigmoid(x: float) -> float:
    if x >= 0.0:
        if x > 35.0:
            return 1.0 - 1e-15
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    if x < -35.0:
        return 1e-15
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(pc / (1.0 - pc))


def group_kfold_indices(groups: Sequence[str], n_splits: int = 5, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    """
    Deterministic balanced GroupKFold: every item sharing a `RescuerID` is placed
    strictly in the SAME fold, eliminating rescuer target & style leakage.
    """
    by_group: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        by_group.setdefault(str(g), []).append(idx)

    # Sort groups deterministically by size descending (with tiny seeded tie-break)
    rng = random.Random(seed)
    group_items = list(by_group.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    folds: List[List[int]] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    for _, idxs in group_items:
        target_fold = min(range(n_splits), key=lambda f: fold_sizes[f])
        folds[target_fold].extend(idxs)
        fold_sizes[target_fold] += len(idxs)

    splits: List[Tuple[List[int], List[int]]] = []
    for f in range(n_splits):
        val_idx = sorted(folds[f])
        val_set = set(val_idx)
        tr_idx = [i for i in range(len(groups)) if i not in val_set]
        splits.append((tr_idx, val_idx))
    return splits


from operator import mul


class RegularizedLinearModel:
    """Standardized L2-regularized Logistic or Ridge model trained via fast mini-batch momentum GD."""

    def __init__(
        self,
        task: str = "binary",
        l2: float = 1e-2,
        lr: float = 0.22,
        epochs: int = 36,
    ) -> None:
        self.task = task
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.means: List[float] = []
        self.stds: List[float] = []
        self.weights: List[float] = []
        self.bias: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "RegularizedLinearModel":
        n = len(X)
        d = len(X[0])
        means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        stds = []
        for j in range(d):
            mj = means[j]
            s = sum((X[i][j] - mj) ** 2 for i in range(n))
            stds.append(math.sqrt(s / n) if s > 1e-12 else 1.0)

        inv_stds = [1.0 / s for s in stds]
        Xs = [[(row[j] - means[j]) * inv_stds[j] for j in range(d)] for row in X]
        w = [0.0] * d
        mean_y = sum(y) / n
        b = logit(mean_y) if self.task == "binary" else mean_y
        vw = [0.0] * d
        vb = 0.0
        beta = 0.80

        lr = self.lr
        l2 = self.l2
        is_bin = self.task == "binary"
        batch_size = min(256, max(64, n // 8))
        order = list(range(n))
        rng = random.Random(42)

        for ep in range(self.epochs):
            rng.shuffle(order)
            cur_lr = lr / (1.0 + 0.04 * ep)
            for start in range(0, n, batch_size):
                batch = order[start : start + batch_size]
                bs = len(batch)
                inv_b = 1.0 / bs
                gw = [0.0] * d
                gb = 0.0
                for i in batch:
                    row = Xs[i]
                    z = b + sum(map(mul, w, row))
                    pred = sigmoid(z) if is_bin else z
                    err = pred - y[i]
                    gb += err
                    for j in range(d):
                        gw[j] += err * row[j]
                gb *= inv_b
                vb = beta * vb + (1.0 - beta) * gb
                b -= cur_lr * vb
                for j in range(d):
                    g = gw[j] * inv_b + l2 * w[j]
                    vw[j] = beta * vw[j] + (1.0 - beta) * g
                    w[j] -= cur_lr * vw[j]

        self.means = [round(v, 6) for v in means]
        self.stds = [round(v, 6) for v in stds]
        self.weights = [round(v, 6) for v in w]
        self.bias = round(b, 6)
        return self

    def predict_raw_one(self, x: Sequence[float]) -> float:
        z = self.bias
        w = self.weights
        m = self.means
        s = self.stds
        for j in range(len(w)):
            z += w[j] * ((x[j] - m[j]) / s[j])
        return z

    def predict_one(self, x: Sequence[float]) -> float:
        z = self.predict_raw_one(x)
        return sigmoid(z) if self.task == "binary" else z

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self.predict_one(x) for x in X]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "linear",
            "task": self.task,
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RegularizedLinearModel":
        m = cls(task=d["task"])
        m.means = d["means"]
        m.stds = d["stds"]
        m.weights = d["weights"]
        m.bias = d["bias"]
        return m


class HistGBDT:
    """
    LightGBM-style Histogram-Binned 2nd-Order Gradient Boosted Decision Trees.

    - Quantile bin edges (up to `max_bins=24` per feature) reduce split search from
      O(N log N) to O(B * D) per node!
    - Exact 2nd-order Newton-Raphson leaf values: -sum(g) / (sum(h) + l2_reg)
    - Exact L2-regularized split gain with `min_child_hess` and `min_gain` pruning
    - Exports ultra-compact nested lists `[f, thr, left, right]` (or float leaf)
      for <1 ms inference in Python AND zero-dependency browser JavaScript!
    """

    def __init__(
        self,
        task: str = "binary",
        n_estimators: int = 55,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        max_bins: int = 24,
        l2_reg: float = 3.0,
        min_child_hess: float = 6.0,
        min_gain: float = 0.08,
        colsample: float = 0.75,
        subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.l2_reg = l2_reg
        self.min_child_hess = min_child_hess
        self.min_gain = min_gain
        self.colsample = colsample
        self.subsample = subsample
        self.seed = seed
        self.base_score: float = 0.0
        self.trees: List[Any] = []
        self.feature_importances: List[float] = []

    def _build_bins(self, X: Sequence[Sequence[float]]) -> Tuple[List[List[float]], List[List[int]]]:
        n = len(X)
        d = len(X[0])
        edges_per_feat: List[List[float]] = []
        binned_cols: List[List[int]] = []
        mb = self.max_bins

        for f in range(d):
            col_vals = [X[i][f] for i in range(n)]
            uniq = sorted(set(col_vals))
            if len(uniq) <= 1:
                edges = []
                bins = [0] * n
            elif len(uniq) <= mb:
                edges = [0.5 * (uniq[k] + uniq[k + 1]) for k in range(len(uniq) - 1)]
                val_to_b = {v: idx for idx, v in enumerate(uniq)}
                bins = [val_to_b[v] for v in col_vals]
            else:
                # Quantile split edges from sorted column
                svals = sorted(col_vals)
                raw_edges = []
                for q in range(1, mb):
                    pos = int(q * n / mb)
                    ev = svals[pos]
                    if not raw_edges or ev > raw_edges[-1] + 1e-12:
                        raw_edges.append(ev)
                edges = raw_edges
                # Binary search binning
                import bisect
                bins = [bisect.bisect_right(edges, v) for v in col_vals]
            edges_per_feat.append(edges)
            binned_cols.append(bins)
        return edges_per_feat, binned_cols

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[float],
        precomputed_bins: Optional[Tuple[List[List[float]], List[List[int]]]] = None,
    ) -> "HistGBDT":
        n = len(X)
        d = len(X[0])
        rng = random.Random(self.seed)
        if precomputed_bins is not None:
            edges_per_feat, binned_cols = precomputed_bins
        else:
            edges_per_feat, binned_cols = self._build_bins(X)
        n_bins_per_feat = [len(e) + 1 for e in edges_per_feat]

        mean_y = sum(y) / max(1, n)
        self.base_score = round(logit(mean_y) if self.task == "binary" else mean_y, 6)
        preds = [self.base_score] * n
        self.trees = []
        self.feature_importances = [0.0] * d

        is_bin = self.task == "binary"
        l2 = self.l2_reg
        min_h = self.min_child_hess
        min_g = self.min_gain
        lr = self.learning_rate
        n_sub = max(32, int(n * self.subsample))
        n_col = max(2, int(d * self.colsample))
        all_idx = list(range(n))
        all_feats = list(range(d))
        max_d = self.max_depth
        feat_imp = self.feature_importances

        def build_node(
            indices: List[int],
            grads: List[float],
            hess: List[float],
            feat_subset: List[int],
            depth: int,
            sum_g: float,
            sum_h: float,
        ) -> Any:
            leaf_val = -sum_g / (sum_h + l2)
            if depth >= max_d or len(indices) < 12 or sum_h < 2.0 * min_h:
                return round(leaf_val * lr, 6)

            parent_score = (sum_g * sum_g) / (sum_h + l2)
            best_gain = min_g
            best_f = -1
            best_b = -1
            best_lg = 0.0
            best_lh = 0.0

            for f in feat_subset:
                nb = n_bins_per_feat[f]
                if nb <= 1:
                    continue
                col = binned_cols[f]
                hg = [0.0] * nb
                hh = [0.0] * nb
                for idx in indices:
                    b = col[idx]
                    hg[b] += grads[idx]
                    hh[b] += hess[idx]

                lg = 0.0
                lh = 0.0
                for b in range(nb - 1):
                    lg += hg[b]
                    lh += hh[b]
                    if lh < min_h:
                        continue
                    rh = sum_h - lh
                    if rh < min_h:
                        break
                    rg = sum_g - lg
                    gain = 0.5 * ((lg * lg) / (lh + l2) + (rg * rg) / (rh + l2) - parent_score)
                    if gain > best_gain:
                        best_gain = gain
                        best_f = f
                        best_b = b
                        best_lg = lg
                        best_lh = lh

            if best_f < 0:
                return round(leaf_val * lr, 6)

            feat_imp[best_f] += best_gain
            col = binned_cols[best_f]
            left_idx = [idx for idx in indices if col[idx] <= best_b]
            right_idx = [idx for idx in indices if col[idx] > best_b]
            if not left_idx or not right_idx:
                return round(leaf_val * lr, 6)

            thr = round(edges_per_feat[best_f][best_b], 6)
            left_node = build_node(left_idx, grads, hess, feat_subset, depth + 1, best_lg, best_lh)
            right_node = build_node(
                right_idx, grads, hess, feat_subset, depth + 1, sum_g - best_lg, sum_h - best_lh
            )
            return [best_f, thr, left_node, right_node]

        for _ in range(self.n_estimators):
            if is_bin:
                grads = [0.0] * n
                hess = [0.0] * n
                for i in range(n):
                    p = sigmoid(preds[i])
                    grads[i] = p - y[i]
                    hess[i] = max(1e-4, p * (1.0 - p))
            else:
                grads = [preds[i] - y[i] for i in range(n)]
                hess = [1.0] * n

            sub_idx = rng.sample(all_idx, n_sub) if n_sub < n else all_idx
            feat_sub = rng.sample(all_feats, n_col) if n_col < d else all_feats
            sg = sum(grads[i] for i in sub_idx)
            sh = sum(hess[i] for i in sub_idx)

            tree = build_node(sub_idx, grads, hess, feat_sub, 0, sg, sh)
            self.trees.append(tree)
            for i in range(n):
                node = tree
                row = X[i]
                while type(node) is list:
                    node = node[2] if row[node[0]] <= node[1] else node[3]
                preds[i] += node

        tot_imp = sum(feat_imp) or 1.0
        self.feature_importances = [round(v / tot_imp, 5) for v in feat_imp]
        return self

    def predict_raw_one(self, x: Sequence[float]) -> float:
        s = self.base_score
        for tree in self.trees:
            node = tree
            while type(node) is list:
                node = node[2] if x[node[0]] <= node[1] else node[3]
            s += node
        return s

    def predict_one(self, x: Sequence[float]) -> float:
        z = self.predict_raw_one(x)
        return sigmoid(z) if self.task == "binary" else z

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self.predict_one(x) for x in X]

    def explain_one(self, x: Sequence[float], feature_names: Sequence[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Lightweight path-based local attribution: tracks leaf deltas attributed
        to each split feature encountered along the decision path of every tree.
        """
        contribs = [0.0] * len(feature_names)
        for tree in self.trees:
            node = tree
            path_feats: List[int] = []
            while type(node) is list:
                f = node[0]
                path_feats.append(f)
                node = node[2] if x[f] <= node[1] else node[3]
            if path_feats:
                share = node / len(path_feats)
                for f in path_feats:
                    contribs[f] += share
        ranked = sorted(range(len(feature_names)), key=lambda i: abs(contribs[i]), reverse=True)[:top_k]
        return [
            {
                "feature": feature_names[i],
                "contribution": round(contribs[i], 4),
                "value": round(float(x[i]), 4),
                "direction": "increases_risk" if contribs[i] >= 0 else "reduces_risk",
            }
            for i in ranked
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "hist_gbdt",
            "task": self.task,
            "base_score": self.base_score,
            "trees": self.trees,
            "feature_importances": self.feature_importances,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HistGBDT":
        m = cls(task=d["task"])
        m.base_score = d["base_score"]
        m.trees = d["trees"]
        m.feature_importances = d.get("feature_importances", [])
        return m


class BaggedTreeForest:
    """Fast Bagged Decision Tree Forest baseline (Random Forest) sharing single histogram binning."""

    def __init__(
        self,
        task: str = "binary",
        n_estimators: int = 18,
        max_depth: int = 5,
        max_bins: int = 16,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.seed = seed
        self.models: List[HistGBDT] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "BaggedTreeForest":
        self.models = []
        base = HistGBDT(task="mse", max_bins=self.max_bins)
        shared_bins = base._build_bins(X)
        for t in range(self.n_estimators):
            tree = HistGBDT(
                task="mse",
                n_estimators=1,
                learning_rate=1.0,
                max_depth=self.max_depth,
                max_bins=self.max_bins,
                l2_reg=2.0,
                min_child_hess=5.0,
                min_gain=0.01,
                colsample=0.40,
                subsample=0.72,
                seed=self.seed + t * 17,
            )
            tree.fit(X, y, precomputed_bins=shared_bins)
            self.models.append(tree)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        inv = 1.0 / max(1, len(self.models))
        out = []
        for x in X:
            v = sum(m.predict_one(x) for m in self.models) * inv
            if self.task == "binary":
                v = max(0.001, min(0.999, v))
            out.append(v)
        return out


class PlattIsotonicCalibrator:
    """
    Hybrid Platt Scaling + Pool-Adjacent-Violators (PAV) Isotonic Probability Calibrator.
    Minimizes ECE & Brier score while guaranteeing strict monotonicity and smooth tails.
    """

    def __init__(self, iso_weight: float = 0.45) -> None:
        self.iso_weight = iso_weight
        self.a: float = 1.0
        self.b: float = 0.0
        self.iso_x: List[float] = []
        self.iso_y: List[float] = []

    def fit(self, raw_probs: Sequence[float], y_true: Sequence[int]) -> "PlattIsotonicCalibrator":
        # 1. Fit Platt scaling on logits
        xs = [logit(p) for p in raw_probs]
        a, b = 1.0, 0.0
        n = max(1, len(xs))
        for ep in range(160):
            ga = 0.0
            gb = 0.0
            for z, y in zip(xs, y_true):
                p = sigmoid(a * z + b)
                err = p - y
                ga += err * z
                gb += err
            step = 0.25 / (1.0 + 0.015 * ep)
            a -= step * (ga / n + 1e-3 * (a - 1.0))
            b -= step * (gb / n)
        self.a = round(a, 6)
        self.b = round(b, 6)

        # 2. Fit PAV isotonic calibration over 20 quantile buckets of Platt-scaled probabilities
        platt_p = [sigmoid(self.a * z + self.b) for z in xs]
        pairs = sorted(zip(platt_p, y_true), key=lambda t: t[0])
        n_b = min(20, max(5, len(pairs) // 60))
        blocks: List[List[float]] = []  # [sum_x, sum_y, count]
        chunk = max(1, len(pairs) // n_b)
        for start in range(0, len(pairs), chunk):
            seg = pairs[start : start + chunk]
            if not seg:
                continue
            sx = sum(t[0] for t in seg)
            sy = sum(t[1] for t in seg)
            blocks.append([sx, sy, float(len(seg))])
            # Pool Adjacent Violators
            while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][2]) > (blocks[-1][1] / blocks[-1][2]):
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]

        self.iso_x = [round(bl[0] / bl[2], 6) for bl in blocks]
        self.iso_y = [round(max(0.002, min(0.998, bl[1] / bl[2])), 6) for bl in blocks]
        return self

    def predict_one(self, raw_prob: float) -> float:
        pp = sigmoid(self.a * logit(raw_prob) + self.b)
        if not self.iso_x:
            return pp
        # Linear interpolation on monotonic isotonic knot points
        ix = self.iso_x
        iy = self.iso_y
        if pp <= ix[0]:
            ip = iy[0]
        elif pp >= ix[-1]:
            ip = iy[-1]
        else:
            ip = iy[-1]
            for k in range(len(ix) - 1):
                if ix[k] <= pp <= ix[k + 1]:
                    span = max(1e-9, ix[k + 1] - ix[k])
                    t = (pp - ix[k]) / span
                    ip = iy[k] + t * (iy[k + 1] - iy[k])
                    break
        out = (1.0 - self.iso_weight) * pp + self.iso_weight * ip
        return max(0.002, min(0.998, out))

    def predict(self, raw_probs: Sequence[float]) -> List[float]:
        return [self.predict_one(p) for p in raw_probs]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iso_weight": self.iso_weight,
            "a": self.a,
            "b": self.b,
            "iso_x": self.iso_x,
            "iso_y": self.iso_y,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlattIsotonicCalibrator":
        c = cls(iso_weight=d.get("iso_weight", 0.45))
        c.a = d["a"]
        c.b = d["b"]
        c.iso_x = d["iso_x"]
        c.iso_y = d["iso_y"]
        return c
