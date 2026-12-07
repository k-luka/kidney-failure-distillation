"""A random survival forest, in numpy, because the baseline has to exist.

Step 4.3's argument is that deep survival models routinely fail to beat RSF and
penalized Cox on tabular data, and that we would rather find that out than a
reviewer would. That argument is only worth making if the baseline is a real
one, so this is Ishwaran's RSF as specified: log-rank splitting, Nelson-Aalen
in the leaves, cumulative hazard averaged over trees.

**Why written rather than imported.** The cluster venv has no scikit-learn, no
scikit-survival and no lifelines (checked on a compute node, job 38979304), and
installing is not mine to do. The same reasoning already applied to the 4.1
head: this repo is JAX/numpy and the survival ecosystem is sklearn-shaped, so
the choice is a from-scratch estimator with tests or a dependency negotiation.
The estimator is smaller than the negotiation.

**Two implementation points that are not incidental.**

*The log-rank statistic is evaluated for every candidate threshold at once.*
The naive form recomputes a risk set per threshold and is O(thresholds x n x
event-times); the form here builds the at-risk and died indicator matrices once
per node and takes a cumulative sum down the feature-sorted order, which gives
every threshold's group-1 counts in one pass. That is the difference between a
forest that fits in a short job and one that does not.

*Missing values go to the majority child, and here that is nearly free.* The
morphometry table is missing exactly where a patient's slides contained no
objects of that structure -- 35% of the tubule columns, 23% of the globally
sclerotic glomerular ones. That is not missing data; it is a count of zero, and
the count is already its own column (`<structure>__n`), which every tree can
split on directly. So the tree never has to infer the missingness pattern from
the values -- it is handed to it -- and the majority-child rule is only
deciding where a handful of rows go after the informative split is already
available. Candidate thresholds are drawn from observed values only.
"""

from __future__ import annotations

import numpy as np


def logrank_all_splits(A, D, n_j, d_j, order):
    """Log-rank statistic for EVERY prefix split of `order`, in one pass.

    `A[i, j]` is 1 when sample i is still at risk at the j-th event time and
    `D[i, j]` is 1 when sample i dies at it; `n_j`/`d_j` are their column sums
    over the whole node. Splitting at position k puts the first k samples of
    `order` in group 1, so group 1's at-risk and death counts at every event
    time are the cumulative sums of the reordered matrices -- which is why this
    costs one cumsum rather than one risk set per threshold.

    Returns an array of length len(order)-1: entry k is the statistic for
    "first k+1 samples go left".
    """
    N1 = np.cumsum(A[order], axis=0)[:-1]          # (k, m) for k = 1..n-1
    D1 = np.cumsum(D[order], axis=0)[:-1]

    # a time where one patient is at risk carries no information and divides
    # by zero in the variance; drop those columns rather than nan-guarding later
    ok = n_j > 1
    if not ok.any():
        return np.zeros(len(order) - 1)
    N1, D1 = N1[:, ok], D1[:, ok]
    n, d = n_j[ok].astype(float), d_j[ok].astype(float)

    p = N1 / n
    U = (D1 - d * p).sum(axis=1)
    V = (d * p * (1.0 - p) * (n - d) / (n - 1.0)).sum(axis=1)
    return np.where(V > 1e-12, U * U / np.maximum(V, 1e-12), 0.0)


def nelson_aalen(time, event, grid):
    """Cumulative hazard on `grid`, from this leaf's own patients.

    The leaf estimate rather than a smoothed one: a survival tree's whole claim
    is that its leaves are homogeneous, so the honest summary of a leaf is the
    unadjusted Nelson-Aalen of the patients in it.
    """
    if not len(time):
        return np.zeros(len(grid))
    at_risk = (time[:, None] >= grid[None, :]).sum(axis=0)
    died = ((time[:, None] == grid[None, :]) & event[:, None]).sum(axis=0)
    inc = np.where(at_risk > 0, died / np.maximum(at_risk, 1), 0.0)
    return np.cumsum(inc)


class _Node:
    __slots__ = ("feature", "threshold", "missing_left", "left", "right", "chf")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.missing_left = True
        self.left = None
        self.right = None
        self.chf = None

    @property
    def is_leaf(self):
        return self.chf is not None


class SurvivalTree:
    """One log-rank tree. Grown on a bootstrap sample by the forest."""

    def __init__(self, grid, mtry, min_leaf=5, max_depth=8, n_thresholds=20,
                 rng=None):
        self.grid = grid
        self.mtry = mtry
        self.min_leaf = min_leaf
        self.max_depth = max_depth
        self.n_thresholds = n_thresholds
        self.rng = rng or np.random.default_rng(0)
        self.root = None

    def fit(self, X, time, event):
        self.root = self._grow(X, time, event, np.arange(len(time)), 0)
        return self

    def _leaf(self, time, event, idx):
        node = _Node()
        node.chf = nelson_aalen(time[idx], event[idx], self.grid)
        return node

    def _grow(self, X, time, event, idx, depth):
        if (len(idx) < 2 * self.min_leaf or depth >= self.max_depth
                or event[idx].sum() < 1):
            return self._leaf(time, event, idx)

        best = self._best_split(X, time, event, idx)
        if best is None:
            return self._leaf(time, event, idx)

        feature, threshold, missing_left = best
        x = X[idx, feature]
        miss = np.isnan(x)
        go_left = np.where(miss, missing_left, x <= threshold)
        left, right = idx[go_left], idx[~go_left]
        if len(left) < self.min_leaf or len(right) < self.min_leaf:
            return self._leaf(time, event, idx)

        node = _Node()
        node.feature, node.threshold, node.missing_left = (
            feature, threshold, missing_left)
        node.left = self._grow(X, time, event, left, depth + 1)
        node.right = self._grow(X, time, event, right, depth + 1)
        return node

    def _best_split(self, X, time, event, idx):
        t, e = time[idx], event[idx]
        ev = np.unique(t[e])
        if not len(ev):
            return None
        A = (t[:, None] >= ev[None, :]).astype(np.float64)
        D = ((t[:, None] == ev[None, :]) & e[:, None]).astype(np.float64)
        n_j, d_j = A.sum(axis=0), D.sum(axis=0)

        candidates = self.rng.choice(X.shape[1], size=min(self.mtry, X.shape[1]),
                                     replace=False)
        best = None
        best_stat = 0.0
        for f in candidates:
            x = X[idx, f]
            obs = ~np.isnan(x)
            n_obs = int(obs.sum())
            if n_obs < 2 * self.min_leaf:
                continue
            xo = x[obs]
            order_obs = np.argsort(xo, kind="mergesort")
            # a split is only real where the value actually changes
            changes = np.where(np.diff(xo[order_obs]) > 0)[0]
            lo, hi = self.min_leaf - 1, n_obs - self.min_leaf - 1
            changes = changes[(changes >= lo) & (changes <= hi)]
            if not len(changes):
                continue
            if len(changes) > self.n_thresholds:
                pick = np.linspace(0, len(changes) - 1,
                                   self.n_thresholds).astype(int)
                changes = changes[np.unique(pick)]

            order = np.where(obs)[0][order_obs]
            stats = logrank_all_splits(A, D, n_j, d_j, order)[changes]
            k = int(np.argmax(stats))
            if stats[k] > best_stat:
                cut = changes[k]
                best_stat = float(stats[k])
                threshold = float(xo[order_obs][cut])
                # missing rows join whichever side is larger, which is where
                # they do least to the leaf estimates
                missing_left = bool(cut + 1 >= n_obs - (cut + 1))
                best = (int(f), threshold, missing_left)
        return best

    def chf(self, X):
        out = np.empty((len(X), len(self.grid)))
        for i, row in enumerate(X):
            node = self.root
            while not node.is_leaf:
                v = row[node.feature]
                go_left = node.missing_left if np.isnan(v) else v <= node.threshold
                node = node.left if go_left else node.right
            out[i] = node.chf
        return out


class RandomSurvivalForest:
    """Bagged log-rank trees; the ensemble cumulative hazard is the prediction.

    `mtry` defaults to sqrt(p), which at 544 morphometry columns is 23 -- the
    point of the forest at p >> n is that most trees never see most columns, so
    a handful of genuinely predictive features are not drowned by 500 that are
    not.
    """

    def __init__(self, n_trees=300, mtry=None, min_leaf=5, max_depth=8,
                 n_thresholds=20, seed=0):
        self.n_trees = n_trees
        self.mtry = mtry
        self.min_leaf = min_leaf
        self.max_depth = max_depth
        self.n_thresholds = n_thresholds
        self.seed = seed
        self.trees = []
        self.grid = None

    def fit(self, X, time, event):
        X = np.asarray(X, float)
        time = np.asarray(time, float)
        event = np.asarray(event).astype(bool)
        if not event.any():
            raise ValueError("a survival forest needs at least one event")

        self.grid = np.unique(time[event])
        mtry = self.mtry or max(1, int(np.sqrt(X.shape[1])))
        rng = np.random.default_rng(self.seed)

        self.trees = []
        for _ in range(self.n_trees):
            boot = rng.integers(0, len(time), len(time))
            # a bootstrap with no events cannot be split on; redraw rather than
            # grow a tree whose root is already a leaf
            tries = 0
            while not event[boot].any() and tries < 20:
                boot = rng.integers(0, len(time), len(time))
                tries += 1
            tree = SurvivalTree(self.grid, mtry, self.min_leaf, self.max_depth,
                                self.n_thresholds,
                                np.random.default_rng(rng.integers(1 << 31)))
            self.trees.append(tree.fit(X[boot], time[boot], event[boot]))
        return self

    def chf(self, X):
        """Ensemble cumulative hazard, (n, len(grid))."""
        X = np.asarray(X, float)
        total = np.zeros((len(X), len(self.grid)))
        for tree in self.trees:
            total += tree.chf(X)
        return total / len(self.trees)

    def risk_at(self, X, horizons):
        """Predicted failure probability at each horizon, (n, len(horizons)).

        `1 - exp(-H(t))`, the standard reading of a cumulative hazard as a
        risk. Kept separate from `mortality` because the paper turns on the
        VALUE and not only the ranking -- stage 3 settled that -- so an arm
        that can only produce an ordering is not enough.
        """
        H = self.chf(X)
        horizons = np.atleast_1d(np.asarray(horizons, float))
        idx = np.searchsorted(self.grid, horizons, side="right") - 1
        out = np.where(idx >= 0, H[:, np.clip(idx, 0, None)], 0.0)
        return 1.0 - np.exp(-out)

    def mortality(self, X):
        """Ishwaran's ensemble mortality: the cumulative hazard summed over the
        grid. A single scalar per patient, and the natural risk score for a
        C-index because it uses the whole curve rather than one horizon."""
        return self.chf(X).sum(axis=1)
