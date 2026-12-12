# Raven · Forecasting Bitcoin over 5 and 30 seconds

Does buying and selling pressure in Bitcoin perpetual futures help predict the next move in the spot market?

I compared predictions made from Binance BTCUSDT spot data with predictions that also use Bybit BTCUSDT linear perpetual trades. **The extra information reduced average error very slightly, but the evidence was inconclusive at both horizons.** The clearest result was a small improvement over predicting no change at five seconds.

## Results on the final 14 hours and 24 minutes

The models were chosen before the final evaluation. Lower root mean squared error (RMSE) is better. The unit is a basis point, or 0.01% of price.

| Horizon | Selected forecast | RMSE (bp) | Predict no change (bp) | Error reduction |
|---|---|---:|---:|---:|
| 5 seconds | Spot-only boosted trees | 7.110951 | 7.137361 | 0.3700% |
| 30 seconds | Ridge regression with perpetual flow | 17.557115 | 17.627076 | 0.3969% |

The five-second model beat no change in each third of the test period. A simpler spot regression did slightly better still (7.105544 bp). The 30-second result was less consistent. These percentages measure reductions in forecast error, not the percentage of correct directions.

**Why compare two regressions?** Comparing the two rows above changes both the forecast horizon and the algorithm. To isolate the effect of perpetual trades, I kept the algorithm, timestamps and horizon fixed and added just two features. RMSE fell by 0.008984% at 5s and 0.023782% at 30s. Both estimates were compatible with zero improvement. See [research decisions](DECISIONS.md) for the design and limitations.

## Run the offline example

Use Python 3.12 in a fresh environment. From the repository root on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python research.py demo --output .demo
python -m unittest discover -s tests -p 'test_research.py'
```

The demo generates four **synthetic** feeds, writes them to Parquet and evaluates the baseline models on later observations. It deliberately plants a relationship between perpetual trades and spot returns. Look for 658 eligible examples out of 720 and inspect `.demo/results/report.json`. Choose a fresh output directory for each run.

## Follow one prediction through the code

1. [Capture](collector.py) records a message when it arrives. A message received after the prediction time must wait for the next prediction, even if its exchange timestamp is earlier.
2. [Quality checks](live_quality.py) identify clock problems and gaps. [Feature construction](research.py) uses quotes and trades available at each whole second.
3. [Walk-forward validation](live_research.py) trains on earlier periods and scores later periods. [Calibration and tree experiments](calibration_extension.py) test how much model complexity helps.
4. [Final evaluation](final_holdout.py) compares the frozen forecasts on shared timestamps. [Tests](tests/) cover timing, missing observations and other failure cases.

This is a source snapshot. The private challenge submission, notebooks, real market data, fitted models and run manifests are excluded. The offline example reproduces the mechanics. Reproducing the reported market scores requires the original captures and manifests. The requirements file covers the demo and its tests. Some research extensions need additional packages or private inputs.

## Authorship

George Moody-Stuart directed the research and made the model-selection decisions. AI assistance was used extensively for implementation, debugging, testing and documentation.
