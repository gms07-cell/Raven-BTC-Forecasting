"""D054 independent routes; identities and saved schemas remain unchanged."""


def routes(binance_streams, bybit_topics):
    eth = 'ethusdt@aggTrade'
    depth = 'orderbook.50.BTCUSDT'
    rest = tuple(x for x in binance_streams if x != eth)
    return [
        ('binance', dict(route_name='binance', allowed_streams=rest,
            endpoint='wss://data-stream.binance.vision/stream?streams=' + '/'.join(rest), compression=None)),
        ('binance', dict(route_name='binance_eth_trade', allowed_streams=(eth,),
            endpoint='wss://stream.binance.com:443/stream?streams=' + eth, compression=None)),
        ('bybit', dict(route_name='bybit', subscriptions=tuple(x for x in bybit_topics if x != depth), compression=None)),
        ('bybit', dict(route_name='bybit_depth', subscriptions=(depth,), compression=None)),
        ('okx', dict(route_name='okx')),
    ]


STREAM_ROUTES = {'binance_ethusdt@aggTrade': 'binance_eth_trade',
                 'bybit_orderbook.50.BTCUSDT': 'bybit_depth'}


def inventory(health, persisted, now):
    """Retain the existing inventory checks and verify each isolated socket."""
    from additional_validation import inventory_status
    result = inventory_status(health, persisted, now)
    for feed, route in health.get('stream_routes', {}).items():
        state = health.get('connections', {}).get(route, {})
        entry = result['feeds'][feed]
        # The legacy venue socket must not mask failure of the dedicated one.
        reason = None
        if state.get('state') != 'receiving':
            reason = state.get('state', 'missing_connection')
        elif state.get('venue') == 'bybit' and not state.get('subscription_confirmed') and now-state.get('connected_us', now)>30_000_000:
            reason = 'subscription_acknowledgement_missing'
        if reason:
            entry['status'] = reason
            result['issues'].append(feed + ': isolated route ' + reason)
        entry['connection_route'] = route
    result['all_expected_operational'] = not result['issues']
    return result
