# Market Trap AI

Predicts whether a Bitcoin breakout is real or a **trap**: price breaks the high or
low of the last 24 candles (6 hours), closes beyond it, then closes back inside
within 4 candles (1 hour).

Trained on real BTCUSDT 15-minute candles from Binance, December 2025 to November 2026.

> **Research project, not financial advice.** The strategy lost money
> after fees on unseen data. Do not trade real money with it.

## Results

**It predicts traps better than guessing, but it does not make money after fees.**

| | Unseen year (Dec 2024 - Nov 2025) | Month-by-month test (May - Nov 2026) |
|---|---|---|
| ROC-AUC (0.5 = guessing) | 0.675 | 0.699 |
| Accuracy | 66.1% | 66.9% |
| Accuracy of always answering "trap" | 57.8% | 57.6% |
| Precision / recall | 65.7% / 86.7% | 67.1% / 83.4% |
| Trades (one at a time, 4-hour hold) | 459 | 243 |
| Average result per trade after 0.10% fees | **-0.04%** (95% range: -0.12% to +0.04%) | +0.07% (95% range: -0.03% to +0.17%) |
| Largest drawdown (sum of trade results) | 33.3% | 9.4% |

The unseen year is the fairer test: the saved model was scored on it once, with nothing
changed. The features and rules were chosen while looking at the 2026 data. The unseen
year is earlier than the training year, so it checks whether the pattern is general,
not how the model would have traded live. Slippage and funding costs are not included.
Full numbers: `reports/unseen_data.json` and `reports/walk_forward.json`.

## Use

```bash
pip install -r requirements.txt
python main.py train                 # walk-forward test, then save the model
python main.py test data/older       # score the saved model on unseen data
python main.py predict               # check the latest closed candle
python -m unittest discover -s tests
```

Candle files are not in the repository. Put Binance BTCUSDT 15-minute monthly files
(`.zip` or `.csv`) in `data/raw/`. `test` refuses data that overlaps the training period.
`predict` needs at least 500 closed candles.

## How it works

| File | Job |
|---|---|
| `src/data_loader.py` | Loads candles; stops on gaps, duplicates or bad prices |
| `src/features.py` | Candle shape, volume, session, level and market context features |
| `src/model.py` | Logistic regression, saved as readable JSON |
| `src/evaluate.py` | Month-by-month testing, fees, one position at a time |
| `config.json` | All settings |

Features never use later candles, and trades enter at the next candle's open. The
tests check both, and also check that the model makes no profit on random prices.
