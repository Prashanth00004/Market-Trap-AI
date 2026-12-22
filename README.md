# Market Trap AI

Predicts whether a Bitcoin breakout is real or a **trap**: price breaks the high or
low of the last 24 candles (6 hours), closes beyond it, then closes back inside
within 4 candles (1 hour).

Trained on real BTCUSDT 15-minute candles from Binance, December 2025 to November 2026.

> **Research project, not financial advice.** The trading profit below is not
> statistically proven. Do not trade real money with it.

## Results

Each month from May to November 2026 was predicted by a model trained only on earlier months.

| | Result |
|---|---|
| ROC-AUC (0.5 = guessing) | 0.699 |
| Accuracy | 66.9% (always answering "trap": 57.6%) |
| Precision / recall | 67.1% / 83.4% |
| Trades (one at a time, 4-hour hold) | 243 |
| Average profit per trade after 0.10% fees | +0.07% (95% range: -0.03% to +0.17%) |
| Profitable months | 4 of 7 |

The model predicts traps better than guessing. Its profit range includes zero, so the
profit could be luck. Slippage and funding costs are not included. The features and
rules were chosen while looking at this same year, so expect worse results on new
data. Full numbers: `reports/walk_forward.json`.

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
