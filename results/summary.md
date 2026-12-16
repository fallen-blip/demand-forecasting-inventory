# Results summary

Run date: 2026-12-16. Backtest: 40 weekly origins, horizon 4 weeks; the first 12 origins pick the model per class, the remaining origins are evaluated (target weeks 2011-05-02 to 2011-11-07). Inventory simulation: weekly review, lead time 2 weeks, backorders.

## Data

- Transaction lines in the source: 1,044,848; sales lines after cleaning: 1,009,189
- Non-product lines removed: 5,884; cancelled units 469,881, of which 437,372 were matched to the original purchase and netted out
- Weeks: 104 complete weeks from 2009-12-07 to 2011-11-28
- SKUs: 500 modelled out of 4683 (58% of units); classes as of 2011-01-31: erratic 323, intermittent 6, lumpy 78, smooth 93

![demand classes](demand_classes.png)

## Forecast accuracy (evaluation origins)

WAPE and bias are volume weighted; MASE is scaled by the in-sample naive error at each origin.

| model | wape | mase | bias | n_skus |
|---|---|---|---|---|
| lightgbm | 0.629 | 0.655 | -8.3% | 500 |
| best_by_class | 0.648 | 0.667 | -7.2% | 500 |
| ses | 0.649 | 0.665 | -7.3% | 500 |
| moving_average | 0.655 | 0.670 | -7.2% | 500 |
| tsb | 0.663 | 0.694 | -5.4% | 500 |
| naive | 0.798 | 0.810 | -4.9% | 500 |
| sba | 0.825 | 0.821 | +7.1% | 500 |
| croston | 0.845 | 0.838 | +12.8% | 500 |
| seasonal_naive | 1.088 | 1.150 | +39.4% | 500 |

Model chosen per class on the selection origins (best_by_class): erratic: moving_average, intermittent: lightgbm, lumpy: lightgbm, smooth: ses

### By demand class

| cls | model | wape | mase | bias | n_skus |
|---|---|---|---|---|---|
| erratic | lightgbm | 0.668 | 0.687 | -9.0% | 323 |
| erratic | ses | 0.695 | 0.705 | -6.8% | 323 |
| erratic | tsb | 0.703 | 0.727 | -5.6% | 323 |
| erratic | best_by_class | 0.704 | 0.710 | -6.7% | 323 |
| erratic | moving_average | 0.704 | 0.710 | -6.7% | 323 |
| erratic | sba | 0.718 | 0.767 | -7.6% | 323 |
| erratic | croston | 0.732 | 0.780 | -2.8% | 323 |
| erratic | naive | 0.848 | 0.851 | -4.8% | 323 |
| erratic | seasonal_naive | 1.128 | 1.173 | +36.3% | 323 |
| intermittent | ses | 0.687 | 0.991 | -8.5% | 6 |
| intermittent | best_by_class | 0.702 | 1.005 | -5.8% | 6 |
| intermittent | lightgbm | 0.702 | 1.005 | -5.8% | 6 |
| intermittent | moving_average | 0.703 | 1.001 | -8.3% | 6 |
| intermittent | tsb | 0.717 | 1.079 | -9.7% | 6 |
| intermittent | sba | 0.741 | 1.149 | -10.9% | 6 |
| intermittent | croston | 0.749 | 1.159 | -6.2% | 6 |
| intermittent | naive | 0.850 | 1.232 | -2.4% | 6 |
| intermittent | seasonal_naive | 0.943 | 1.519 | -10.7% | 6 |
| lumpy | best_by_class | 0.813 | 0.357 | -26.5% | 78 |
| lumpy | lightgbm | 0.813 | 0.357 | -26.5% | 78 |
| lumpy | ses | 0.913 | 0.371 | -26.5% | 78 |
| lumpy | moving_average | 0.914 | 0.370 | -28.2% | 78 |
| lumpy | naive | 1.023 | 0.420 | -14.1% | 78 |
| lumpy | tsb | 1.079 | 0.452 | -8.6% | 78 |
| lumpy | seasonal_naive | 2.168 | 0.932 | +112.1% | 78 |
| lumpy | sba | 3.656 | 1.080 | +244.7% | 78 |
| lumpy | croston | 3.809 | 1.119 | +262.9% | 78 |
| smooth | tsb | 0.494 | 0.758 | -4.0% | 93 |
| smooth | best_by_class | 0.497 | 0.755 | -4.5% | 93 |
| smooth | ses | 0.497 | 0.755 | -4.5% | 93 |
| smooth | moving_average | 0.501 | 0.762 | -4.2% | 93 |
| smooth | ets | 0.505 | 0.768 | -1.3% | 93 |
| smooth | sba | 0.507 | 0.770 | -7.0% | 93 |
| smooth | lightgbm | 0.508 | 0.775 | -3.4% | 93 |
| smooth | croston | 0.513 | 0.780 | -2.1% | 93 |
| smooth | naive | 0.647 | 0.967 | -3.6% | 93 |
| smooth | seasonal_naive | 0.803 | 1.227 | +34.5% | 93 |

![WAPE by class](wape_by_class.png)

## From forecast error to inventory

Each method drives the same order-up-to policy with a 95% target service level. A target service level is an input; the fill rate is what actually happened. `value_at_target_fill` is the average stock value each method needs to actually serve 90% of units from stock, read off its curve below (n/a if it never gets there).

| method | wape | mase | bias | fill_rate | cycle_service | avg_inventory_value | value_at_target_fill |
|---|---|---|---|---|---|---|---|
| lightgbm | 0.629 | 0.655 | -8.3% | 88.4% | 91.9% | 249,431 | 280,814 |
| best_by_class | 0.648 | 0.667 | -7.2% | 87.9% | 90.6% | 260,948 | 303,652 |
| moving_average | 0.655 | 0.670 | -7.2% | 87.8% | 90.3% | 265,974 | 312,460 |
| tsb | 0.663 | 0.694 | -5.4% | 88.2% | 92.1% | 283,104 | 320,431 |
| sba | 0.825 | 0.821 | +7.1% | 87.4% | 91.3% | 331,230 | 389,106 |
| seasonal_naive | 1.088 | 1.150 | +39.4% | 93.8% | 96.0% | 611,564 | 464,778 |

![service frontier](service_frontier.png)

### All service levels

| method | service_level | fill_rate | cycle_service | avg_on_hand_units | avg_inventory_value |
|---|---|---|---|---|---|
| best_by_class | 80.0% | 78.3% | 82.2% | 100,702 | 157,757 |
| best_by_class | 85.0% | 81.4% | 85.0% | 116,437 | 181,819 |
| best_by_class | 90.0% | 84.5% | 87.8% | 136,910 | 213,083 |
| best_by_class | 95.0% | 87.9% | 90.6% | 168,237 | 260,948 |
| best_by_class | 98.0% | 90.6% | 92.9% | 204,446 | 316,246 |
| best_by_class | 99.0% | 92.0% | 93.9% | 228,974 | 353,690 |
| best_by_class | 99.5% | 93.0% | 94.7% | 251,604 | 388,247 |
| lightgbm | 80.0% | 78.4% | 83.8% | 93,069 | 147,723 |
| lightgbm | 85.0% | 81.6% | 86.5% | 108,374 | 171,352 |
| lightgbm | 90.0% | 84.8% | 89.2% | 128,296 | 202,132 |
| lightgbm | 95.0% | 88.4% | 91.9% | 158,899 | 249,431 |
| lightgbm | 98.0% | 91.2% | 94.0% | 194,380 | 304,226 |
| lightgbm | 99.0% | 92.6% | 95.0% | 218,440 | 341,399 |
| lightgbm | 99.5% | 93.6% | 95.8% | 240,705 | 375,790 |
| moving_average | 80.0% | 78.2% | 81.6% | 102,354 | 160,412 |
| moving_average | 85.0% | 81.3% | 84.4% | 118,344 | 185,071 |
| moving_average | 90.0% | 84.4% | 87.2% | 139,113 | 217,035 |
| moving_average | 95.0% | 87.8% | 90.3% | 170,898 | 265,974 |
| moving_average | 98.0% | 90.5% | 92.8% | 207,612 | 322,471 |
| moving_average | 99.0% | 91.8% | 93.8% | 232,455 | 360,682 |
| moving_average | 99.5% | 92.9% | 94.5% | 255,368 | 395,914 |
| sba | 80.0% | 76.1% | 82.5% | 144,150 | 200,839 |
| sba | 85.0% | 79.6% | 85.2% | 165,341 | 231,316 |
| sba | 90.0% | 83.2% | 88.0% | 192,715 | 270,843 |
| sba | 95.0% | 87.4% | 91.3% | 234,455 | 331,230 |
| sba | 98.0% | 90.5% | 93.9% | 282,641 | 401,164 |
| sba | 99.0% | 92.1% | 95.1% | 315,234 | 448,542 |
| sba | 99.5% | 93.3% | 95.8% | 345,274 | 492,306 |
| seasonal_naive | 80.0% | 87.3% | 91.3% | 317,305 | 395,469 |
| seasonal_naive | 85.0% | 89.4% | 92.8% | 359,382 | 446,847 |
| seasonal_naive | 90.0% | 91.5% | 94.3% | 413,045 | 512,471 |
| seasonal_naive | 95.0% | 93.8% | 96.0% | 493,896 | 611,564 |
| seasonal_naive | 98.0% | 95.5% | 97.1% | 585,984 | 724,709 |
| seasonal_naive | 99.0% | 96.4% | 97.7% | 647,857 | 800,752 |
| seasonal_naive | 99.5% | 96.9% | 98.1% | 705,013 | 871,083 |
| tsb | 80.0% | 78.0% | 84.1% | 106,008 | 168,295 |
| tsb | 85.0% | 81.1% | 86.6% | 122,909 | 195,099 |
| tsb | 90.0% | 84.5% | 89.1% | 144,808 | 229,852 |
| tsb | 95.0% | 88.2% | 92.1% | 178,374 | 283,104 |
| tsb | 98.0% | 91.2% | 94.4% | 217,224 | 344,778 |
| tsb | 99.0% | 92.7% | 95.5% | 243,560 | 386,634 |
| tsb | 99.5% | 93.8% | 96.1% | 267,861 | 425,303 |

![example forecasts](example_forecasts.png)
