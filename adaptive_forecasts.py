"""E012 fixed recency, causal adaptation, and chronological ensemble methods.

This module has no data loader and cannot open either holdout. Adaptive updates
only consume labels whose complete horizon has ended strictly before a forecast.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import research as r
import microstructure_models as mm

SECOND = 1_000_000
HALF_LIFE_SECONDS = 3600
REFRESH_SECONDS = 60
RIDGE_STRENGTH = .01
STACK_STRENGTH = .001


def finite(x, y=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Nonempty finite feature matrix required')
    if y is None:
        return x
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError('Finite matching labels required')
    return x, y


@dataclass
class Transform:
    clip: object
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x, fields):
        x = finite(x)
        if len(fields) != x.shape[1]:
            raise ValueError('Feature names do not match')
        untouched = [i for i, name in enumerate(fields) if name in r.MODELS['perp_flow']]
        clip = mm.Clip.fit(x, untouched)
        xx = clip.apply(x)
        scale = xx.std(axis=0)
        scale[scale < 1e-12] = 1.
        return cls(clip, xx.mean(axis=0), scale)

    def apply(self, x):
        x = finite(x)
        if x.shape[1] != len(self.mean):
            raise ValueError('Feature width changed')
        z = (self.clip.apply(x) - self.mean) / self.scale
        return np.column_stack((np.ones(len(x)), z))


def solve(gram, cross, weight):
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError('Positive effective weight required')
    penalty = np.eye(len(cross)) * RIDGE_STRENGTH
    penalty[0, 0] = 0.
    result = np.linalg.solve(gram / weight + penalty, cross / weight)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite fitted coefficients')
    return result


@dataclass
class RecentRidge:
    transform: Transform
    gram: np.ndarray
    cross: np.ndarray
    weight: float
    at_us: int
    coefficients: np.ndarray
    last_label_end_us: int

    @classmethod
    def fit(cls, times, x, y, fields, at_us, horizon_s):
        x, y = finite(x, y)
        times = np.asarray(times, np.int64)
        if times.shape != y.shape or np.any(np.diff(times) <= 0):
            raise ValueError('Strictly increasing training times required')
        if int(times[-1]) + horizon_s * SECOND >= at_us:
            raise ValueError('Training label is not yet available')
        transform = Transform.fit(x, fields)
        z = transform.apply(x)
        weights = np.exp2(-(at_us - times) / (HALF_LIFE_SECONDS * SECOND))
        gram = z.T @ (z * weights[:, None])
        cross = z.T @ (y * weights)
        count = float(weights.sum())
        return cls(transform, gram, cross, count, int(at_us), solve(gram, cross, count),
                   int(times[-1]) + horizon_s * SECOND)

    def predict(self, x):
        return self.transform.apply(x) @ self.coefficients

    def update(self, at_us, times, x, y, horizon_s):
        times = np.asarray(times, np.int64)
        if at_us < self.at_us:
            raise ValueError('Adaptive clock moved backwards')
        if len(times):
            x, y = finite(x, y)
            ends = times + horizon_s * SECOND
            if times.shape != y.shape or np.any(np.diff(times) <= 0):
                raise ValueError('Unordered update examples')
            if ends.max() >= at_us or ends.min() <= self.last_label_end_us:
                raise ValueError('Unavailable or repeated update label')
        decay = float(np.exp2(-(at_us-self.at_us)/(HALF_LIFE_SECONDS*SECOND)))
        gram = self.gram * decay; cross = self.cross * decay; count = self.weight * decay
        if len(times):
            z = self.transform.apply(x)
            weights = np.exp2(-(at_us-times)/(HALF_LIFE_SECONDS*SECOND))
            gram += z.T @ (z*weights[:, None]); cross += z.T @ (y*weights)
            count += float(weights.sum())
        coef = solve(gram, cross, count)
        self.gram, self.cross, self.weight = gram, cross, count
        self.at_us, self.coefficients = int(at_us), coef
        if len(times):
            self.last_label_end_us = int(ends[-1])


def online_predict(model, times, x, y, horizon_s):
    """Prequential predictions, then future updates; policy fixed before scoring.

    Each minute's first eligible decision refreshes from already matured labels.
    Missing wall-clock intervals are never compressed into artificial samples.
    """
    x, y = finite(x, y); times = np.asarray(times, np.int64)
    if times.shape != y.shape or np.any(np.diff(times) <= 0) or times[0] < model.at_us:
        raise ValueError('Unordered adaptive prediction times')
    ends = times + horizon_s*SECOND
    output = np.empty(len(y), dtype=np.float64); traces=[]; cursor=0
    groups = np.r_[0, np.flatnonzero(np.diff(times//(REFRESH_SECONDS*SECOND)))+1, len(times)]
    for left, right in zip(groups[:-1], groups[1:]):
        decision = int(times[left])
        matured = int(np.searchsorted(ends, decision, side='left'))
        assert cursor <= matured <= left
        if matured > cursor:
            model.update(decision, times[cursor:matured], x[cursor:matured], y[cursor:matured], horizon_s)
        else:
            model.update(decision, [], [], [], horizon_s)
        assert model.last_label_end_us < decision
        output[left:right] = model.predict(x[left:right])
        traces.append(dict(decision_us=decision, prediction_first_us=int(times[left]),
                           prediction_last_us=int(times[right-1]), previous_cursor=cursor,
                           matured_cursor=matured, new_labels=matured-cursor,
                           last_label_end_us=model.last_label_end_us,
                           effective_weight=model.weight, coefficients=model.coefficients.tolist()))
        cursor=matured
    return output, traces


def convex_weights(predictions, target):
    """Exact small convex quadratic on nonnegative weights with sum <= 1.

    The remaining weight belongs to zero. Enumerate all faces of the simplex;
    this solves one fitting objective, not a validation search over ensembles.
    """
    x, y = finite(predictions, target)
    m = x.shape[1]
    if not 1 <= m <= 8:
        raise ValueError('Only a fixed small committee is supported')
    gram=x.T@x/len(y)+STACK_STRENGTH*max(float(np.mean(y*y)),1e-12)*np.eye(m)
    cross=x.T@y/len(y); best=np.zeros(m); best_loss=0.
    for size in range(1,m+1):
        for indices in combinations(range(m), size):
            ix=np.asarray(indices); g=gram[np.ix_(ix,ix)]; b=cross[ix]
            unconstrained=np.linalg.solve(g,b)
            candidates=[unconstrained]
            v=np.linalg.solve(g,np.ones(size))
            candidates.append(unconstrained-v*(unconstrained.sum()-1)/v.sum())
            for small in candidates:
                if np.min(small)<-1e-10 or small.sum()>1+1e-10:continue
                weights=np.zeros(m);weights[ix]=np.maximum(small,0.)
                if weights.sum()>1:weights/=weights.sum()
                loss=float(weights@gram@weights-2*cross@weights)
                if loss<best_loss:best_loss=loss;best=weights
    return dict(weights=best, zero_weight=float(1-best.sum()), objective_change=best_loss,
                n=len(y), regularisation=STACK_STRENGTH)
