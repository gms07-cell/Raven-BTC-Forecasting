"""E011 preregistration: future depth/history/ETH forecasts, prepared not run.

Dates and comparisons are intentionally fixed. No original or new reserved
holdout reader exists. Altering this protocol requires a new recorded decision.
"""
from datetime import datetime, timezone
import hashlib
import json

SECOND = 1_000_000
STEP = 250_000
DAY = 86400 * SECOND
START = 1796515200000000  # 2026-12-06 00:00 UTC
END = START + 4 * DAY    # 2026-12-10 00:00 UTC; reserved day starts here
RESERVED_END = END + DAY
PROTECTED_END = 1796344800000000
ORIGINAL_RUN = '20261201T003957460487Z-aebbbe41'
ADDITIONAL_RUN = '20261205T193636Z-8f0f5032'
PLAN_SHA = '6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d'
FOLDS = tuple((START + i * DAY, START + (i + 1) * DAY) for i in (1, 2, 3))
HISTORY_SECONDS = 34
HORIZONS = (5, 30)
WINDOWS = (1, 3, 5)
SEED = 20261206
MIN_COVERAGE = .90
MAX_SHARED_GAP_SECONDS = 900
MIN_BLOCK_ROWS = 240
MIN_BLOCKS_PER_DAY = 200
MINIMUM_CAPTURE_SECONDS = 86400
MIN_PURGED_ROWS = int(.89 * 86400)
READINESS_NOT_BEFORE = END + 120 * SECOND

# Canonical identities, with no prediction-market/options/context feeds.
FEEDS = {
    'spot_quote': ('data/raw/binance_spot/BTCUSDT/bookTicker', ORIGINAL_RUN),
    'spot_trade': ('data/raw/binance_spot/BTCUSDT/aggTrade', ORIGINAL_RUN),
    'perp_quote': ('data/raw/bybit_linear/BTCUSDT/bookTicker', ORIGINAL_RUN),
    'perp_trade': ('data/raw/bybit_linear/BTCUSDT/trade', ORIGINAL_RUN),
    'spot_depth': ('data/additional/raw/future_unreviewed/binance_btcusdt@depth20@100ms', ADDITIONAL_RUN),
    'perp_depth': ('data/additional/raw/future_unreviewed/bybit_orderbook.50.BTCUSDT', ADDITIONAL_RUN),
    'eth_spot_quote': ('data/additional/raw/future_unreviewed/binance_ethusdt@bookTicker', ADDITIONAL_RUN),
    'eth_spot_trade': ('data/additional/raw/future_unreviewed/binance_ethusdt@aggTrade', ADDITIONAL_RUN),
    'eth_perp_quote': ('data/additional/raw/future_unreviewed/bybit_orderbook.1.ETHUSDT', ADDITIONAL_RUN),
    'eth_perp_trade': ('data/additional/raw/future_unreviewed/bybit_publicTrade.ETHUSDT', ADDITIONAL_RUN),
}
ORIGINAL_FEEDS = ('spot_quote', 'spot_trade', 'perp_quote', 'perp_trade')
DEPTH_FIELDS = ('imb5', 'imb10', 'imb20', 'bid_conc5', 'ask_conc5',
                'bid_width20_bp', 'ask_width20_bp', 'log_depth20')
HISTORY_FIELDS = ('imb_change', 'mean_imb', 'signed_depth_change',
                  'gross_depth_change', 'late_minus_early_change')


def depth_fields(venue):
    return [f'{venue}_depth_{x}' for x in DEPTH_FIELDS]


def history_fields(venue):
    return [f'{venue}_history_{x}_{w}s' for w in WINDOWS for x in HISTORY_FIELDS]


def eth_fields():
    return [f'{venue}_{x}' for venue in ('eth_spot', 'eth_perp') for x in
            [*(f'return_{w}s' for w in (1, 3, 5, 15, 30)), 'spread_bp',
             'queue_imbalance', 'weighted_mid_bp', 'flow_5s', 'flow_30s']]


def models():
    import research as r
    import microstructure_data as md
    q = md.feature_groups()['Q']
    s = q + depth_fields('spot')
    d = s + depth_fields('perp')
    sh = d + history_fields('spot')
    dh = d + history_fields('spot') + history_fields('perp')
    return {'H2': ('R', list(r.MODELS['spot_pressure'])),
            'H3': ('R', list(r.MODELS['perp_flow'])),
            'T_spot': ('T', list(r.MODELS['spot_pressure'])),
            'T_Q': ('T', q), 'T_S': ('T', s), 'T_D': ('T', d),
            'T_DSH': ('T', sh), 'T_DH': ('T', dh),
            'T_DHE': ('T', dh + eth_fields())}


def pairs(horizon):
    if horizon not in HORIZONS:
        raise ValueError('Unregistered horizon')
    return [('T_Q', 'T_spot'), ('H3', 'H2'), ('T_S', 'T_Q'),
            ('T_D', 'T_S'), ('T_DSH', 'T_D'), ('T_DH', 'T_D'),
            ('T_DH', 'T_DSH'), ('T_DHE', 'T_DH'),
            ('T_DHE', 'T_spot' if horizon == 5 else 'H3'),
            *((name, 'zero') for name in models())]


def config():
    import calibration_extension as ce
    return dict(experiment='E011', registration_status='PREPARED_NOT_RUN', start_us=START,
        development_end_us=END, reserved_end_us=RESERVED_END, folds=FOLDS,
        original_holdout_end_us=PROTECTED_END, plan_sha256=PLAN_SHA, feeds=FEEDS,
        horizons=HORIZONS, history_seconds=HISTORY_SECONDS, depth_step_us=STEP,
        depth_age_limit_us=500_000, other_quote_age_limit_us=2*SECOND,
        trade_age_limit_us=2*SECOND, allowed_source_ahead_us=SECOND,
        depth_fields=DEPTH_FIELDS, history_fields=HISTORY_FIELDS,
        history_windows_seconds=WINDOWS, models=models(),
        primary_pairs={str(h): pairs(h) for h in HORIZONS},
        minimum_day_coverage=MIN_COVERAGE, maximum_shared_gap_seconds=MAX_SHARED_GAP_SECONDS,
        minimum_block_rows=MIN_BLOCK_ROWS, minimum_blocks_per_day=MIN_BLOCKS_PER_DAY,
        minimum_purged_rows=MIN_PURGED_ROWS,
        readiness_not_before_us=READINESS_NOT_BEFORE, purge_seconds=30,
        tree=ce.TREE, ridge_strength=.01, clip_quantiles=[.001,.999],
        bootstrap_draws=10000, bootstrap_block_seconds=300, seed=SEED,
        prior_primary_comparisons=309, planned_primary_comparisons=36,
        planned_learned_fits=54, planned_tuning_trials=0,
        evaluated_at_registration=0,
        inference='paired fixed wall-clock blocks; stratified by validation day; Holm across36',
        rule='positive pooled and each-day savings; no worse MAE; positive non-tail and spaced savings; Holm<.05; zero benchmark separately required',
        minimum_rmse_percent_improvement=None,
        objective='BTC Binance spot midpoint log-return prediction only; 5s/30s',
        original_holdout_readable=False, reserved_day_readable=False,
        automatic_start=False)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest():
    return hashlib.sha256(canonical(config()).encode()).hexdigest()


def iso(us):
    return datetime.fromtimestamp(us / SECOND, timezone.utc).isoformat()
