# Research decisions

Retrospective public summary prepared 12 December 2026. Results below come from the completed study. No market evaluation was rerun for publication.

## What could the model know?

The target was the change in the Binance BTCUSDT spot midpoint, measured as 10,000 times the log ratio of future to current midpoint. The midpoint averages the best bid and ask. Using local receipt times prevents a delayed exchange message from leaking into an earlier prediction.

The study ran from 1 December 2026 at 00:40 UTC to 4 December at 00:40 UTC. The final 20% began on 3 December at 10:16 UTC. The split was fixed by elapsed time. Removing stale quotes, suspect clock intervals and examples crossing gaps left 185,945 eligible development seconds. Moving the split to recover missing rows would have changed the question after seeing the data.

## Which inputs helped?

Across 82,621 shared validation timestamps, the five-second results illustrate the difference between adding spot information and adding perpetual flow.

| Ridge model | Inputs added at this step | 5s RMSE (bp) | 30s RMSE (bp) |
|---|---|---:|---:|
| H1 | Two recent spot returns | 3.286751 | 8.354954 |
| H2 | Spread, bid/ask size imbalance and two spot trade-flow measures | 3.257071 | 8.340189 |
| H3 | Perpetual buy/sell imbalance over 5s and 30s | 3.256893 | 8.339117 |

H2 changes several inputs at once. Its improvement cannot be attributed to spot trades alone. H3 isolates perpetual flow. Approximately three quarters of its reduction in squared error came from the last validation fold. H4 delayed perpetual information by two seconds as a timing diagnostic.

## Why choose different models?

A shallow boosted tree using H2 inputs helped at five seconds and lost ground at thirty seconds. The initial rule required gains at both horizons. After seeing development results, I allowed separate choices and selected the spot tree at 5s and H3 at 30s. This was an adaptive decision. Reusing development data across many experiments increases the risk of choosing a lucky winner.

## What survived the final check?

The one-time evaluation retained 50,979 of 51,840 seconds. Adjacent forecasts share much of the same future price path, so the effective sample is much smaller. The analysis used blocks of observations, checked separate periods and adjusted for multiple comparisons.

The five-second tree beat no change, though H2 had slightly lower error than the tree. The thirty-second comparison against no change remained inconclusive. Both H3 versus H2 comparisons lost in the middle third and had intervals including zero. The selected forecasts were left unchanged. A new claim about consistency across market conditions would require independent data.
