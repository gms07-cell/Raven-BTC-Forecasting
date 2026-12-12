"""D040: E008 inference-resolution correction, without fitting any model.

The frozen original report remains unchanged. This supplement uses the same
contrasts, block definition, seed and decision criteria, with 10,000 resamples.
It does not make repeatedly inspected development data independent evidence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import subprocess

import numpy as np

import calibration_extension as ce
import live_research as live
import microstructure_models as m
import microstructure_research as e
import research as r

REPLICATES = 10000
SOURCES = ('microstructure_inference.py', 'tests/test_microstructure_inference.py')


def block_draws(a, b, replicates=REPLICATES):
    """Reproduce the original first 2,000 draws, then extend the same RNG stream."""
    if replicates < 100 or replicates % 100:
        raise ValueError('Use a positive multiple of 100 resamples')
    for field in ('ts_local', 'fold', 'actual_bp', 'tail'):
        if not np.array_equal(a[field].to_numpy(), b[field].to_numpy()):
            raise ValueError('Unequal paired cohorts')
    y = a['actual_bp'].to_numpy()
    pa, pb = a['prediction_bp'].to_numpy(), b['prediction_bp'].to_numpy()
    ts, folds = a['ts_local'].to_numpy(), a['fold'].to_numpy()
    if not len(y) or not np.isfinite([y, pa, pb]).all():
        raise ValueError('Finite nonempty predictions required')
    if np.any(np.diff(ts) <= 0):
        raise ValueError('Strict chronological ordering required')
    gain = (y-pb)**2 - (y-pa)**2
    boundary = np.r_[True, (np.diff(ts) != r.SECOND) | (np.diff(folds) != 0) |
                     ((ts[1:]//(300*r.SECOND)) != (ts[:-1]//(300*r.SECOND)))]
    block = np.cumsum(boundary)-1
    sums, sizes = np.bincount(block, weights=gain), np.bincount(block)
    rng = np.random.default_rng(m.SEED)
    draws = []
    for _ in range(replicates//100):
        ix = rng.integers(0, len(sums), size=(100, len(sums)))
        draws.extend((sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)).tolist())
    return np.asarray(draws), float(gain.mean()), len(sums)


def describe(draws, observed, blocks):
    return dict(blocks=blocks, replicates=len(draws),
                mse_gain_ci95=np.quantile(draws, [.025, .975]).tolist(),
                approximate_one_sided_p=float((1+np.sum(draws-observed >= observed))/(1+len(draws))),
                interpretation='exploratory block resampling; previously inspected development')


def adjust(contrasts):
    order = np.argsort([x['approximate_one_sided_p'] for x in contrasts])
    running = 0.
    for i, index in enumerate(order):
        row = contrasts[index]
        running = max(running, (len(order)-i)*row['approximate_one_sided_p'])
        row['holm_p_within_E008'] = min(1., running)
        row['bonferroni_p_including_prior_primary'] = min(1., row['approximate_one_sided_p']*(148+len(contrasts)))
    return contrasts


def registered_keys():
    return [(h, a, b) for h in (5, 30) for a, b in m.pairs(h)]


def supplement(predictions, original):
    contrasts = original['contrasts']
    keys = [(x['horizon_s'], x['candidate'], x['reference']) for x in contrasts]
    if keys != registered_keys() or len(keys) != 108:
        raise ValueError('Changed or reordered registered contrasts')
    corrected = []
    for prior in contrasts:
        h, a, b = prior['horizon_s'], prior['candidate'], prior['reference']
        draws, observed, blocks = block_draws(e.select(predictions, h, a), e.select(predictions, h, b))
        prefix = describe(draws[:2000], observed, blocks)
        if any(prefix[k] != prior[k] for k in prefix):
            raise ValueError('Original 2,000-replicate result does not reproduce')
        row = deepcopy(prior)
        row.update(describe(draws, observed, blocks))
        corrected.append(row)
    adjust(corrected)
    recommendations = {}
    for h in (5, 30):
        incumbent = 'T_spot' if h == 5 else 'perp_flow'
        qualified = [x['candidate'] for x in corrected if x['horizon_s'] == h and
                     x['candidate'] in m.MODELS and x['reference'] == incumbent and
                     x['passes_adoption_gate'] and x['holm_p_within_E008'] < .05]
        recommendations[str(h)] = dict(incumbent=incumbent, qualified=qualified,
            status='candidates_for_review' if qualified else 'retain_incumbent',
            note='No automatic replacement, final freeze or independent validation')
    return dict(contrasts=corrected, recommendation=recommendations,
                replicates=REPLICATES, original_prefix_reproduced=True,
                real_primary_comparisons=len(corrected), cumulative_primary_comparisons=256,
                new_fits=0, new_comparisons=0, holdout_value_reads=0, new_collection_reads=0)


def freeze(root, original_release, output):
    root, original_release = Path(root).resolve(), Path(original_release).resolve()
    release = live.load(original_release)
    ce.verify_protected(root, release['source_sha256'])
    ce.verify_protected(root, release['protected']['protected_sha256'])
    payload = dict(created_utc=e.utc(), amendment='D040', replicates=REPLICATES,
        original_release=str(original_release), original_release_sha256=e.q.digest(original_release),
        source_sha256={n:e.q.digest(root/n) for n in SOURCES},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        registered_keys=registered_keys(), original_outer_scores_inspected=False)
    r.save_json(output, payload)
    return payload


def run(root, freeze_path, freeze_sha, output):
    root, output = Path(root).resolve(), Path(output)
    live.require_hash(freeze_path, freeze_sha)
    frozen = live.load(freeze_path)
    if output.exists():
        raise FileExistsError('Preserve the inference supplement; no silent rerun')
    if frozen['replicates'] != REPLICATES or frozen['registered_keys'] != [list(x) for x in registered_keys()]:
        raise ValueError('Changed registered correction')
    ce.verify_protected(root, frozen['source_sha256'])
    live.require_hash(frozen['original_release'], frozen['original_release_sha256'])
    release = live.load(frozen['original_release'])
    ce.verify_protected(root, release['source_sha256'])
    ce.verify_protected(root, release['protected']['protected_sha256'])
    attempt = live.load(root/'.runtime/live-extension-E008-attempt.json')
    if attempt['status'] != 'COMPLETE' or attempt['release_sha256'] != frozen['original_release_sha256']:
        raise ValueError('Original matching E008 run must be complete')
    report_path = root/'.runtime/E008-results/report.json'
    live.require_hash(report_path, attempt['report_sha256'])
    original = live.load(report_path)
    prediction_path = root/'.runtime/E008-results/predictions.parquet'
    live.require_hash(prediction_path, original['predictions_sha256'])
    plan, _, _, _ = e.old.load_bound_inputs(root)
    predictions = e.q.guarded_read(prediction_path, plan.development_end_us)
    result = supplement(predictions, original)
    result.update(completed_utc=e.utc(), amendment='D040', freeze_sha256=freeze_sha,
        source_commit=frozen['source_commit'], source_sha256=frozen['source_sha256'],
        original_report_sha256=attempt['report_sha256'], predictions_sha256=original['predictions_sha256'],
        note='Original 2,000-resample report retained. This corrects finite p-value resolution only; no independent confirmation.')
    r.save_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','run'))
    parser.add_argument('--root', default='.')
    parser.add_argument('--input', required=True)
    parser.add_argument('--sha')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.root, args.input, args.output)
    else:
        if not args.sha:
            parser.error('--sha is required for run')
        run(args.root, args.input, args.sha, args.output)
    print('Inference operation complete; no models fitted.')


if __name__ == '__main__':
    main()
