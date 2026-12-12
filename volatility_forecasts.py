"""E014 causal volatility representations and conservative return forecasts.

Targets always remain signed midpoint returns in basis points. Feature floors,
clipping and forecast shrinkage are fitted only inside the training interval.
No collector, raw-data reader or holdout evaluator is provided here.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

SECOND = 1_000_000
WINDOWS = (60, 300)
RIDGE_STRENGTH = .01
FLOOR_QUANTILE = .01
ABSOLUTE_FLOOR_BP = 1e-6
CLIP_QUANTILES = (.001, .999)
SPOT_FIELDS = ('spot_return_5s', 'spot_return_30s', 'spot_spread_bp',
               'spot_queue_imbalance', 'spot_flow_5s', 'spot_flow_30s')
PERP_FIELDS = SPOT_FIELDS + ('perp_flow_5s', 'perp_flow_30s')
BASES = ('H2', 'H3', 'V_H2', 'V_H3')
CANDIDATES = ('V_H2', 'V_H3', 'C_H2', 'C_H3', 'CV_H2', 'CV_H3')
CALIBRATED = {'C_H2':'H2', 'C_H3':'H3', 'CV_H2':'V_H2', 'CV_H3':'V_H3'}


def ordered_times(times):
    original = np.asarray(times)
    if original.ndim != 1 or not len(original) or original.dtype.kind not in 'iu':
        raise ValueError('Nonempty integer microsecond timestamps required')
    times = original.astype(np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Timestamps must be strictly increasing')
    return times


def causal_volatility(times, midpoint, clock_intervals=()):
    """RMS of one-second returns ending strictly BEFORE the decision time.

    Require every increment in each elapsed-time window; gaps, invalid quotes
    and reviewed clock exclusions reset history. Eligibility/targets are never
    inputs. The first possible 300s estimate needs 301 past grid seconds.
    """
    times = ordered_times(times)
    mid = np.asarray(midpoint, float)
    if mid.shape != times.shape:
        raise ValueError('Midpoint shape differs from timestamp shape')
    good = np.isfinite(mid) & (mid > 0)
    for lo, hi in clock_intervals:
        if lo >= hi:
            raise ValueError('Empty or reversed clock interval')
        good &= ~((times >= lo) & (times < hi))
    returns = np.full(len(mid), np.nan)
    ix = np.flatnonzero(good[1:] & good[:-1] & (np.diff(times) == SECOND)) + 1
    returns[ix] = 1e4 * (np.log(mid[ix]) - np.log(mid[ix-1]))
    finite = np.isfinite(returns)
    squares = np.r_[0., np.cumsum(np.where(finite, returns*returns, 0.))]
    counts = np.r_[0, np.cumsum(finite)]
    result = {}
    for window in WINDOWS:
        out = np.full(len(mid), np.nan)
        right = np.arange(window, len(mid)); left = right-window
        valid = ((counts[right]-counts[left] == window)
                 & (times[right]-times[left] == window*SECOND))
        out[right[valid]] = np.sqrt(np.maximum(0., (squares[right]-squares[left])[valid]/window))
        result[f'vol_{window}s_bp'] = out
    return result


def base_fields(name):
    if name not in BASES:
        raise ValueError('Unregistered base pipeline')
    return PERP_FIELDS if name.endswith('H3') else SPOT_FIELDS


def extra_names(fields):
    pressure = [f for f in fields if f.endswith(('imbalance', 'flow_5s', 'flow_30s'))]
    return ('return_5s_over_vol', 'return_30s_over_vol', 'spread_over_vol',
            'log_vol_300s', 'log_vol_60_over_300') + tuple(f+'_times_vol' for f in pressure)


def matrix(data, fields, mask):
    out = np.column_stack([np.asarray(data[name], float)[mask] for name in fields])
    if not len(out) or not np.isfinite(out).all():
        raise ValueError('Expected a nonempty finite feature matrix')
    return out


def extra_matrix(data, fields, mask, floor):
    v300 = np.asarray(data['vol_300s_bp'], float)[mask]
    v60 = np.asarray(data['vol_60s_bp'], float)[mask]
    if not np.isfinite([v300, v60]).all() or np.any(v300 < 0) or np.any(v60 < 0):
        raise ValueError('Complete nonnegative past volatility is required')
    scale = np.maximum(v300, floor); fast = np.maximum(v60, floor)
    cols = [np.asarray(data['spot_return_5s'])[mask]/(scale*np.sqrt(5)),
            np.asarray(data['spot_return_30s'])[mask]/(scale*np.sqrt(30)),
            np.asarray(data['spot_spread_bp'])[mask]/scale,
            np.log(scale), np.log(fast/scale)]
    for name in fields:
        if name.endswith(('imbalance', 'flow_5s', 'flow_30s')):
            cols.append(np.asarray(data[name])[mask]*scale)
    out = np.column_stack(cols)
    if not np.isfinite(out).all():
        raise ValueError('Non-finite volatility features')
    return out


@dataclass
class FeatureTransform:
    fields: tuple
    aware: bool
    floor_bp: float | None
    clip_low: np.ndarray | None
    clip_high: np.ndarray | None

    @classmethod
    def fit(cls, data, mask, name):
        fields = base_fields(name)
        matrix(data, fields, mask)
        if not name.startswith('V_'):
            return cls(fields, False, None, None, None)
        vol = np.asarray(data['vol_300s_bp'], float)[mask]
        if not len(vol) or not np.isfinite(vol).all() or np.any(vol < 0):
            raise ValueError('Invalid training volatility')
        positive = vol[vol > 0]
        floor = max(ABSOLUTE_FLOOR_BP, float(np.quantile(positive, FLOOR_QUANTILE)) if len(positive) else 0.)
        xx = extra_matrix(data, fields, mask, floor)
        low, high = np.quantile(xx, CLIP_QUANTILES, axis=0)
        return cls(fields, True, floor, low, high)

    def apply(self, data, mask):
        raw = matrix(data, self.fields, mask)
        if not self.aware:
            return raw
        extra = extra_matrix(data, self.fields, mask, self.floor_bp)
        return np.column_stack((raw, np.clip(extra, self.clip_low, self.clip_high)))

    def metadata(self):
        return dict(fields=list(self.fields), extra_fields=list(extra_names(self.fields)) if self.aware else [],
                    floor_bp=self.floor_bp, clip_low=self.clip_low.tolist() if self.aware else None,
                    clip_high=self.clip_high.tolist() if self.aware else None)


@dataclass
class Pipeline:
    transform: FeatureTransform
    fitted: object

    @classmethod
    def fit(cls, data, target, mask, name, decision_us):
        import research
        times = ordered_times(data['ts_local'])
        target, mask = np.asarray(target, float), np.asarray(mask, bool)
        if target.shape != times.shape or mask.shape != times.shape or mask.sum() < 2:
            raise ValueError('Training arrays or sample size invalid')
        if np.any(times[mask]+30*SECOND >= decision_us):
            raise PermissionError('Training label reaches a prediction boundary')
        transform = FeatureTransform.fit(data, mask, name)
        fitted = research.fit_ridge(transform.apply(data, mask), target[mask], RIDGE_STRENGTH)
        return cls(transform, fitted)

    def predict(self, data, mask):
        return self.fitted.predict(self.transform.apply(data, mask))


def learn_shrinkage(times, prediction, target, outer_start_us, minimum=2000):
    """One bounded scalar from chronological INNER held-forward predictions.

    Alpha in [0,1] may reduce a forecast, never amplify it, change its sign or
    introduce an intercept. No outer validation outcome may enter this fit.
    """
    times = ordered_times(times)
    p, y = np.asarray(prediction, float), np.asarray(target, float)
    if p.shape != times.shape or y.shape != times.shape or not np.isfinite([p, y]).all():
        raise ValueError('Invalid inner calibration arrays')
    if np.any(times+30*SECOND >= outer_start_us):
        raise PermissionError('Calibration outcome reaches outer validation')
    if len(p) < minimum:
        raise ValueError('Insufficient chronological inner predictions')
    denominator = float(p@p)
    alpha = float(np.clip(float(p@y)/denominator, 0., 1.)) if denominator/len(p) > 1e-12 else 0.
    return dict(alpha=alpha, n=len(p), mean_prediction_square=denominator/len(p),
                last_label_end_us=int(times[-1]+30*SECOND),
                fallback='negligible_prediction_mean_square' if denominator/len(p) <= 1e-12 else None)
