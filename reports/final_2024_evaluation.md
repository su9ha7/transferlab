# Final locked evaluation: 2024

Train 2020-2023 (1331 rows) → test 2024 (335 rows). Dataset `market_acceleration_features_2020_2024_season_position.csv`; 60 features; median imputation fit on training rows; `RandomForestRegressor(n_estimators=500, max_features=0.5, min_samples_leaf=10, random_state=42, n_jobs=-1)`; scikit-learn 1.9.1. Run once; not used for model selection.

## Headline

| Metric | Model | Naive (next = current) | Improvement |
|---|---|---|---|
| MAE | €7,054,359 | €8,590,746 | 17.88% |
| RMSE | €11,255,854 | €12,436,116 | 9.49% |
| Median absolute error | €3,915,005 | €5,000,000 | 21.70% |

Predictions: **335**. Model closer than naive on 67.8% of players.

## Empirical forecast range on 2024 (calibrated on 2021-2023, applied unchanged)

| Range | Nominal | 2024 coverage |
|---|---|---|
| Absolute-error range | 80% | 77.3% |
| Absolute-error range | 90% | 86.0% |
| Relative (value-scaled) range | 80% | 77.6% |
| Relative (value-scaled) range | 90% | 90.4% |

## Error distribution

| Percentile of absolute error | 25th | 50th | 75th | 90th | 95th | 99th |
|---|---|---|---|---|---|---|
| € | €1,275,635 | €3,915,005 | €8,989,859 | €18,152,629 | €24,461,112 | €40,930,121 |

| Age Band | Rows | MAE | Naive MAE | Improvement | 80% abs coverage | 80% rel coverage |
|---|---|---|---|---|---|---|
| <20 | 27 | €10,996,116 | €9,907,407 | -11.0% | 56% | 56% |
| 20-22 | 69 | €9,450,169 | €10,942,029 | +13.6% | 67% | 71% |
| 23-25 | 89 | €10,559,695 | €10,584,270 | +0.2% | 64% | 79% |
| 26-29 | 100 | €4,133,613 | €7,030,000 | +41.2% | 92% | 90% |
| 30+ | 50 | €1,221,584 | €4,208,000 | +71.0% | 98% | 72% |

| Value Band | Rows | MAE | Naive MAE | Improvement | 80% abs coverage | 80% rel coverage |
|---|---|---|---|---|---|---|
| <€1M | 3 | €3,738,514 | €4,083,333 | +8.4% | 100% | 0% |
| €1-5M | 15 | €3,266,575 | €3,776,667 | +13.5% | 87% | 33% |
| €5-10M | 40 | €2,828,336 | €4,687,500 | +39.7% | 95% | 72% |
| €10-25M | 116 | €5,487,534 | €7,004,310 | +21.7% | 87% | 76% |
| €25-50M | 115 | €7,482,528 | €9,226,087 | +18.9% | 75% | 84% |
| €50M+ | 46 | €15,061,257 | €16,260,870 | +7.4% | 39% | 89% |

| Position | Rows | MAE | Naive MAE | Improvement | 80% abs coverage | 80% rel coverage |
|---|---|---|---|---|---|---|
| Attack | 89 | €9,325,144 | €10,634,831 | +12.3% | 72% | 74% |
| Defender | 124 | €5,981,192 | €7,086,290 | +15.6% | 81% | 79% |
| Goalkeeper | 25 | €2,580,995 | €4,528,000 | +43.0% | 96% | 84% |
| Midfield | 97 | €7,495,666 | €9,685,567 | +22.6% | 73% | 77% |

## Largest errors

| Player | Age | Position | Current | Actual next | Predicted | Abs. error |
|---|---|---|---|---|---|---|
| Erling Haaland | 24 | Attack | €180,000,000 | €200,000,000 | €144,471,697 | €55,528,303 |
| Igor Thiago | 23 | Attack | €18,000,000 | €65,000,000 | €14,898,110 | €50,101,890 |
| Rodri | 28 | Midfield | €110,000,000 | €50,000,000 | €93,386,389 | €43,386,389 |
| Nico O'Reilly | 19 | Defender | €18,000,000 | €70,000,000 | €26,707,175 | €43,292,825 |
| Antoine Semenyo | 25 | Attack | €40,000,000 | €80,000,000 | €43,656,305 | €36,343,695 |
| Elliot Anderson | 22 | Midfield | €32,000,000 | €75,000,000 | €39,046,234 | €35,953,766 |
| Jérémy Doku | 22 | Attack | €50,000,000 | €75,000,000 | €40,085,542 | €34,914,458 |
| Alexander Isak | 25 | Attack | €120,000,000 | €85,000,000 | €119,582,988 | €34,582,988 |
| Alexis Mac Allister | 26 | Midfield | €100,000,000 | €70,000,000 | €103,872,722 | €33,872,722 |
| Iliman Ndiaye | 24 | Attack | €22,000,000 | €55,000,000 | €22,776,737 | €32,223,263 |
| Reece James | 25 | Defender | €30,000,000 | €60,000,000 | €28,314,793 | €31,685,207 |
| João Pedro | 23 | Attack | €50,000,000 | €80,000,000 | €48,534,457 | €31,465,543 |
| James Garner | 23 | Midfield | €18,000,000 | €45,000,000 | €15,350,177 | €29,649,823 |
| Mateus Fernandes | 20 | Midfield | €15,000,000 | €50,000,000 | €20,681,471 | €29,318,529 |
| Morgan Rogers | 22 | Attack | €55,000,000 | €90,000,000 | €62,041,376 | €27,958,624 |