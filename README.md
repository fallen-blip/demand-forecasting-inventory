# Demand forecasting and inventory simulation

[![ci](https://github.com/fallen-blip/demand-forecasting-inventory/actions/workflows/ci.yml/badge.svg)](https://github.com/fallen-blip/demand-forecasting-inventory/actions/workflows/ci.yml)

Weekly demand forecasts for each SKU of an online gift retailer, compared on a rolling-origin backtest, and then
pushed through an order-up-to inventory policy to see what each forecast means for stock and service. The models
range from a naive forecast to the classic intermittent demand methods (Croston, SBA, TSB) and a global LightGBM
model across all SKUs, with a simple rule that picks the best model per demand class. Everything runs from one
command line tool, and a GitHub Actions workflow reruns it on the real data and commits the results.

## Why this matters

A forecast is only useful to a planner through the decisions it drives: how much to order, how much safety stock
to hold, and how often the shelf runs empty. Two forecasts with similar error can need very different amounts of
stock to hit the same service level, for example when one of them is biased or when its errors are harder to
predict. So this project does not stop at WAPE. Each forecasting method feeds the same replenishment policy, with
safety stock sized from that method's own past errors, and the outputs are the numbers a planning team actually
tracks: fill rate, cycle service level and average inventory value. Most SKUs in a catalogue like this one sell
intermittently, which is where the standard accuracy metrics and the standard safety stock formulas are weakest,
so the results are also broken down by demand class.

## Dataset

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning
Repository: all transactions of a UK based online retailer of giftware between 1 December 2009 and 9 December 2011,
about a million invoice lines. Many customers are wholesalers.

> Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

The dataset is licensed under [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The data is not stored in this repository; `dfi download` fetches it from UCI.

Columns used: `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`.

## Method

### Cleaning

The rules live in `src/demand_forecast/cleaning.py` and the lists in `configs/default.yaml`.

1. Drop lines with a missing stock code, date, quantity or price.
2. Upper-case stock codes so `85123a` and `85123A` are the same SKU.
3. Drop stock codes that are not merchandise: an explicit list (POST, DOT, M, BANK CHARGES, AMAZONFEE, ADJUST,
   ADJUST2, D, C2, PADS, TEST001, TEST002, S, B, CRUK and a few more), any code starting with `GIFT_`, `TEST` or
   `ADJUST`, and any code without a digit. Merchandise codes in this dataset always contain digits, so the last rule
   also catches fee and service codes that are not on the list.
4. Keep normal invoices (starting with a digit) and cancellations (starting with `C`); bad debt adjustments
   (`A...`) are dropped.
5. Sales are lines on normal invoices with a positive quantity and a positive price. Negative quantities on normal
   invoices are stock write-offs, not demand.
6. Cancellations are netted against the purchase they cancel. Each cancellation line is matched to the most recent
   earlier purchase line of the same customer and stock code, and the cancelled quantity is subtracted from that line.
   This keeps the correction in the week of the original order. It matters here because the data has a few very large
   orders that were cancelled within minutes. Cancellations with no customer ID or no matching earlier purchase are
   dropped.
7. The two yearly sheets of the workbook are stacked; an invoice that appears in both is kept once.

### Weekly panel and SKU selection

Sales are summed per SKU and week (Monday to Sunday). The partial first and last weeks are dropped. Each SKU gets a
row for every week from its first sale to the end of the data, with zeros in weeks without sales; weeks before its
first sale are not treated as zero demand.

SKUs are selected using only data before the first backtest origin: at least 26 weeks of history and 8 weeks with
sales by then, and the top 500 by units sold (configurable). Choosing SKUs on the full history would quietly favour
items that are still selling at the end of the test period.

### Demand classes

Each SKU is classified with the Syntetos-Boylan scheme, again on data before the first origin:

| class | ADI (average weeks between demand) | CV squared of demand size |
|---|---|---|
| smooth | < 1.32 | < 0.49 |
| erratic | < 1.32 | >= 0.49 |
| intermittent | >= 1.32 | < 0.49 |
| lumpy | >= 1.32 | >= 0.49 |

### Models

| model | type | notes |
|---|---|---|
| `naive` | local | last week's demand |
| `seasonal_naive` | local | same week last year (52 weeks); moving average when there is less than a year |
| `moving_average` | local | mean of the last 8 weeks |
| `ses` | local | simple exponential smoothing, alpha 0.2 |
| `croston` | local | smoothed demand size over smoothed interval, alpha 0.1 |
| `sba` | local | Syntetos-Boylan approximation: Croston times (1 - alpha/2) to remove its upward bias |
| `tsb` | local | Teunter-Syntetos-Babai: smoothed probability of demand times smoothed size; decays when an item stops selling |
| `ets` | local | statsmodels Holt with damped additive trend, fitted for smooth SKUs only |
| `lightgbm` | global | one model for all SKUs, direct multi-horizon (horizon is a feature), tweedie loss |
| `best_by_class` | selector | per class, the model with the lowest WAPE on the early origins |

Croston, SBA, TSB, SES and the naive methods are written in numpy in `models/local.py`, with the exact
initialisation spelled out in the docstrings and checked against hand-computed examples in the tests.

LightGBM features, all computed from weeks up to the forecast anchor:

- demand lags 1 to 4, moving averages over 4, 8, 13 and 26 weeks, 8-week standard deviation, share of weeks with
  demand, expanding ADI, weeks since the last sale and SKU age;
- the same week last year for the SKU;
- calendar from the data itself: store-wide demand in the same week last year relative to the trailing year, a flag
  for weeks when the shop was effectively closed last year (the Christmas shutdown shows up this way) and a flag for
  last year's peak weeks, plus week of year and month. No holiday list from outside the data is used;
- price: last price paid, its ratio to the trailing 52-week median, and its 4-week change;
- a smoothed SKU target encoding (the SKU's mean weekly demand up to the anchor, shrunk towards the all-SKU mean).
  Demand features and the target are divided by it, so one model can serve fast and slow movers.

### Backtest design

Rolling origin with weekly origins. At every origin each model is refitted on the history up to that week and
forecasts the next 4 weeks. The first 12 origins are the selection phase, used only to choose the model per demand
class (and only with forecasts whose target week falls before the evaluation phase starts). The remaining 28
origins are the evaluation phase, and all reported accuracy and inventory numbers come from it.

```mermaid
flowchart LR
    H["History up to origin t"] --> F["Refit every model"]
    F --> P["Forecast weeks t+1 to t+4"]
    P --> S{"Origin in the first 12?"}
    S -- yes --> SEL["Selection phase: pick best model per class"]
    S -- no --> EV["Evaluation phase: accuracy and inventory simulation"]
    EV --> N["Move origin forward one week"]
    SEL --> N
    N --> H
```

Leakage is handled by construction: the backtest hands each model a view of the panel cut at the origin, so nothing
after the origin is reachable. The MASE scale (mean absolute week-on-week change) is also computed from the history
at each origin. The tests check this directly by replacing all demand and prices after an origin with random values
and asserting that every model's forecast is unchanged.

Metrics, overall and by demand class:

- **WAPE**: sum of absolute errors over sum of actuals.
- **MASE**: mean absolute error over the in-sample naive error, per SKU and origin, then averaged.
- **Bias**: total forecast over total actual minus 1.

### Inventory simulation

For each SKU, forecasting method and target service level (80% to 99.5%), the evaluation weeks are replayed with a
periodic review order-up-to policy:

- review every week, lead time 2 weeks (configurable), so each order must cover L + R = 3 weeks;
- order-up-to level = forecast for the next 3 weeks + z x sigma, where z comes from the target service level and
  sigma is the RMSE of that method's past 3-week cumulative errors for the SKU. Only errors whose 3-week window was
  fully observed at the review date are used (up to the most recent 26);
- unmet demand is **backordered** and served first when stock arrives. I chose backorders over lost sales because
  many customers in this dataset are wholesalers placing repeat orders, and because lost sales would make the
  recorded sales a censored measure of demand. Fill rate only counts units served from stock in the week they were
  ordered, so late units do not count as served;
- the simulation starts in a steady state (two weeks of forecast demand already on order).

Outputs per method and service level: fill rate (units served from stock / demand), cycle service level (share of
SKU-weeks ending without backorders), average on-hand units and average inventory value at each SKU's median price
before the test period. The frontier chart plots inventory value against achieved fill rate for each method, so you
can read off how much stock each forecast needs to reach a given service.

## How to run

Requires Python 3.10 or newer.

```bash
pip install -e ".[dev]"          # add ,parquet to cache data as parquet instead of pickle

dfi run --sample                 # whole pipeline on synthetic data, offline, under a minute
dfi run                          # real data: download, prepare, backtest, simulate, report

# or step by step
dfi download
dfi prepare
dfi backtest
dfi simulate
dfi report

pytest -q
ruff check .
```

All settings are in `configs/default.yaml` (pass another file with `--config`). The real run writes to
`data/processed/` and `results/`; the sample run writes to `data/sample/` and `results_sample/`, so it never touches
the real outputs. The first real run downloads the archive from UCI and converts the Excel workbook to a cached
table once, which takes a few minutes; later runs reuse the cached copy.

The `pipeline` workflow runs `dfi run` on GitHub Actions (manually or when the code or config changes on `main`),
uploads `results/` as an artifact and commits it back to the repository.

## Results

From the pipeline run on the real data (16 December 2026): 500 SKUs covering 58% of units sold, 28 evaluation
origins with a 4-week horizon (target weeks 2 May to 7 November 2011), lead time 2 weeks.

**Accuracy.** The global LightGBM model is the most accurate overall, but the simple methods are close behind.

| model | WAPE | MASE | bias |
|---|---:|---:|---:|
| LightGBM (global) | 0.629 | 0.655 | -8.3% |
| best model per class | 0.648 | 0.667 | -7.2% |
| SES | 0.649 | 0.665 | -7.3% |
| moving average (8 weeks) | 0.655 | 0.670 | -7.2% |
| TSB | 0.663 | 0.694 | -5.4% |
| naive | 0.798 | 0.810 | -4.9% |
| SBA | 0.825 | 0.821 | +7.1% |
| Croston | 0.845 | 0.838 | +12.8% |
| seasonal naive | 1.088 | 1.150 | +39.4% |

**Inventory.** Each method drives the same order-up-to policy. To actually serve 90% of units from stock:

| method | average inventory value needed |
|---|---:|
| LightGBM | 280,814 |
| best model per class | 303,652 |
| moving average | 312,460 |
| TSB | 320,431 |
| SBA | 389,106 |
| seasonal naive | 464,778 |

What the run shows:

1. **Better forecasts mean less stock, and the gap is bigger in stock than in WAPE.** LightGBM's WAPE is 4% lower
   than the moving average's, but it needs about 10% less inventory for a 90% fill rate, and about 28% less than SBA.
2. **Most SKUs here are erratic, not intermittent.** 323 of 500 SKUs are erratic, 93 smooth, 78 lumpy and only 6
   intermittent, because many customers are wholesalers who order often but in very different sizes.
3. **Croston and SBA over-forecast lumpy items badly** (bias +263% and +245% on the lumpy class), so they need the
   most stock. TSB, which decays when an item stops selling, does much better on the same items.
4. **Seasonal naive is the worst forecast** (WAPE 1.09, bias +39%). With only one previous year, last year's
   Christmas peak and one-off big orders get copied forward.
5. **Picking a model per class on early origins did not beat one global model.** The selector chose the moving
   average for erratic SKUs on the first 12 origins, but LightGBM was better on the later ones.
6. **The target service level is not what you get.** At a 95% target, LightGBM reached an 88.4% fill rate. The
   z x sigma safety stock assumes normal errors, which is optimistic for erratic and lumpy demand. Reading the
   frontier chart at the fill rate you need is safer than trusting the target.


The full tables and charts are in [results/summary.md](results/summary.md), and every number is also in
[results/metrics.json](results/metrics.json).

| what | where |
|---|---|
| Accuracy by model, overall and by demand class | [results/summary.md](results/summary.md) |
| Fill rate, service level and inventory value by method | [results/summary.md](results/summary.md) |
| Inventory vs fill rate frontier | `results/service_frontier.png` |
| WAPE by demand class | `results/wape_by_class.png` |
| Demand class map | `results/demand_classes.png` |
| Example forecasts | `results/example_forecasts.png` |

## Limitations

- **One retailer, one category.** Giftware with a strong pre-Christmas peak and a shop that closes over Christmas.
  The ranking of methods may not carry over to other businesses.
- **Short history.** About two years of weekly data, so a seasonal model needs nearly all of the first year
  before the backtest starts, and ETS cannot fit a 52-week seasonal component. The year-ago features only have one
  previous year to learn from.
- **No promotions, stock-outs or lead time data.** Sales are used as demand, so weeks when the retailer was out of
  stock look like weeks with low demand. Prices are the prices paid, not list prices or promotion flags.
- **Assumed policy parameters.** Lead time and review period are the same for every SKU and the simulation assumes
  backorders, unlimited supplier capacity and no order minimums or pack sizes.
- **Normal safety stock.** z x sigma assumes roughly normal cumulative errors, which is optimistic for lumpy items;
  the gap between target and achieved service per class shows where that breaks down.
- **SKU survivorship.** Only SKUs with enough history before the first origin are modelled, so new launches during
  the test period are excluded. SKUs that stop selling during the test period are kept.
- **Cancellation matching.** Cancellations are matched to the most recent earlier purchase by the same customer;
  anonymous cancellations and those with no earlier purchase in the data are dropped.
- **Value at median price.** Inventory value uses each SKU's median selling price as a stand-in for unit cost.

## Project layout

```
.
├── configs/default.yaml          # all settings
├── src/demand_forecast/
│   ├── cli.py                    # dfi command
│   ├── pipeline.py               # the steps: download, prepare, backtest, simulate, report
│   ├── data.py                   # download, workbook reading, column normalisation
│   ├── cleaning.py               # cleaning rules and cancellation netting
│   ├── panel.py                  # weekly panel, zero filling, SKU selection
│   ├── classification.py         # ADI / CV squared classes
│   ├── models/
│   │   ├── local.py              # naive, seasonal naive, moving average, SES, Croston, SBA, TSB
│   │   ├── ets.py                # statsmodels exponential smoothing
│   │   └── gbm.py                # global LightGBM model and features
│   ├── backtest.py               # rolling-origin backtest
│   ├── selector.py               # best model per demand class
│   ├── metrics.py                # WAPE, MASE, bias
│   ├── simulation.py             # order-up-to inventory simulation
│   ├── report.py, charts.py      # summary.md, metrics.json, PNG charts
│   ├── synthetic.py              # synthetic data with the same schema, for tests and --sample
│   └── storage.py, config.py     # file and config helpers
├── tests/                        # pytest suite, runs offline in seconds
├── results/                      # committed by the pipeline workflow
└── .github/workflows/            # ci.yml (lint, tests) and pipeline.yml (real run)
```

## License

Code: MIT, see [LICENSE](LICENSE). Data: CC BY 4.0, see the dataset citation above.
