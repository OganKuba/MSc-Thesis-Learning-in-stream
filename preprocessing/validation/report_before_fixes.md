# Data validation report: data generated BEFORE the fixes (old ARFF files)

- Generated: 2026-11-01T21:29:27
- Data: `config paths`
- Checks: 84, passed: 65, failed: 19

## experiment configs

| Check | Status | Detail |
|---|---|---|
| master_experiments_adaptive.json: YahooFinance reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/yahoo_finance/data/arff/yahoo_finance.arff |
| master_experiments_adaptive.json: YahooFinance label_batch/persistence_lag = 80 | PASS | {'label_batch': 80, 'persistence_lag': 80} |
| master_experiments_adaptive.json: NYCTaxi reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/nyc_taxi/data/arff/nyc_taxi.arff |
| master_experiments_adaptive.json: NYCTaxi label_batch/persistence_lag = 20 | PASS | {'label_batch': 20, 'persistence_lag': 20} |
| master_experiments_adaptive.json: NHTS reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/data/arff/nhts.arff |
| master_experiments_adaptive.json: NHTS label_batch/persistence_lag = 1 | PASS | {'label_batch': 1, 'persistence_lag': 1} |
| master_experiments_adaptive.json: YahooFinance reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/yahoo_finance/data/arff/yahoo_finance.arff |
| master_experiments_adaptive.json: YahooFinance label_batch/persistence_lag = 80 | PASS | {'label_batch': 80, 'persistence_lag': 80} |
| master_experiments_adaptive.json: NYCTaxi reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/nyc_taxi/data/arff/nyc_taxi.arff |
| master_experiments_adaptive.json: NYCTaxi label_batch/persistence_lag = 20 | PASS | {'label_batch': 20, 'persistence_lag': 20} |
| master_experiments_adaptive.json: NHTS reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/data/arff/nhts.arff |
| master_experiments_adaptive.json: NHTS label_batch/persistence_lag = 1 | PASS | {'label_batch': 1, 'persistence_lag': 1} |
| master_experiments_regression.json: YahooFinance reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/yahoo_finance/data/arff/yahoo_finance_reg.arff |
| master_experiments_regression.json: YahooFinance label_batch = 80 | PASS | {'label_batch': 80} |
| master_experiments_regression.json: NYCTaxi reads a preprocessing ARFF | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/nyc_taxi/data/arff/nyc_taxi_reg.arff |
| master_experiments_regression.json: NYCTaxi label_batch = 20 | PASS | {'label_batch': 20} |

## YahooFinance

| Check | Status | Detail |
|---|---|---|
| yahoo_finance.arff exists | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/yahoo_finance/data/arff/yahoo_finance.arff |
| yahoo_finance.arff: 33 features + target, target last | **FAIL** | 36 features, last = target |
| yahoo_finance.arff: unique attribute names | PASS |  |
| yahoo_finance.arff: row count | PASS | 198,899 (expected 198,899) |
| yahoo_finance.arff: no missing values | PASS | 0 missing |
| yahoo_finance.arff: numeric values finite | PASS | 0 non-finite |
| yahoo_finance.arff: nominal values within header | PASS |  |
| yahoo_finance.arff: no constant feature | PASS |  |
| yahoo_finance.arff: target classes | PASS | DOWN 32.2%, NEUTRAL 31.9%, UP 35.9% |
| ARFF rows in the same order as the features CSV | PASS |  |
| every day has all 80 tickers (one time step = 80 rows) | **FAIL** | 2489 days, 198,899 rows, first day 2015-02-10 |
| rows ordered by date, then ticker | PASS |  |
| daily_return_lag1 equals the previous day's return (causal lags) | PASS |  |
| target = next-day adjusted-close return, thresholds +-0.5% | **FAIL** | 936 mismatches |

## Yahoo Finance

| Check | Status | Detail |
|---|---|---|
| checks ran to completion | **FAIL** | KeyError: 'Column not found: gap' |

## NYCTaxi

| Check | Status | Detail |
|---|---|---|
| zones.json: 20 distinct zones | PASS | [237, 236, 132, 161, 186, 142, 162, 48, 170, 230, 239, 141, 163, 79, 234, 138, 68, 107, 238, 263] |
| zones.json: every zone has neighbours | PASS |  |
| zones.json: adjacency symmetric among selected zones | PASS | [] |
| nyc_taxi.arff exists | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/nyc_taxi/data/arff/nyc_taxi.arff |
| nyc_taxi.arff: 18 features + target, target last | **FAIL** | 19 features, last = demand_level |
| nyc_taxi.arff: unique attribute names | PASS |  |
| nyc_taxi.arff: row count | PASS | 405,306 (expected 405,306) |
| nyc_taxi.arff: no missing values | PASS | 0 missing |
| nyc_taxi.arff: numeric values finite | PASS | 0 non-finite |
| nyc_taxi.arff: nominal values within header | PASS |  |
| nyc_taxi.arff: no constant feature | PASS |  |
| nyc_taxi.arff: target classes | PASS | HIGH 49.1%, LOW 50.9% |
| stream zones = zones.json | **FAIL** |  |
| every hour has all 20 zones (one time step = 20 rows) | **FAIL** | 26,277 hours, 405,306 rows |
| rows ordered by hour, then zone | PASS |  |
| hourly grid without gaps (only the spring DST hour is missing) | **FAIL** | largest gap 97 h, 2-hour gaps: 14725 (expected 60) |
| trip_count_lag1 equals the previous hour (causal lags) | **FAIL** |  |
| rolling_mean_4h = mean of the 4 previous hours | **FAIL** |  |
| is_holiday matches the holiday calendar | **FAIL** | 29 holiday days |
| HIGH share per zone between 35% and 65% | **FAIL** | 21.1% - 58.1% |
| nyc_taxi_reg.arff exists | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/nyc_taxi/data/arff/nyc_taxi_reg.arff |
| nyc_taxi_reg.arff: 18 features + target, target last | **FAIL** | 15 features, last = trip_count |
| nyc_taxi_reg.arff: unique attribute names | PASS |  |
| nyc_taxi_reg.arff: row count | PASS | 405,306 (expected 405,306) |
| nyc_taxi_reg.arff: no missing values | PASS | 0 missing |
| nyc_taxi_reg.arff: numeric values finite | PASS | 0 non-finite |
| nyc_taxi_reg.arff: nominal values within header | PASS |  |
| nyc_taxi_reg.arff: no constant feature | PASS |  |
| regression target = trip_count of the same row | PASS |  |
| leak test (skipped with --quick) | PASS | skipped |

## NHTS

| Check | Status | Detail |
|---|---|---|
| 2009: each TRPTRANS code mapped to one class | PASS |  |
| 2009: every mapped TRPTRANS code occurs in the raw trip file | PASS | unused: [] |
| 2017: each TRPTRANS code mapped to one class | PASS |  |
| 2017: every mapped TRPTRANS code occurs in the raw trip file | PASS | unused: [] |
| 2022: each TRPTRANS code mapped to one class | PASS |  |
| 2022: every mapped TRPTRANS code occurs in the raw trip file | PASS | unused: [] |
| nhts.arff exists | PASS | /home/kubog/MSc-Thesis-Learning-in-stream/preprocessing/data/arff/nhts.arff |
| nhts.arff: 16 features + target, target last | PASS | 16 features, last = mode_target |
| nhts.arff: unique attribute names | PASS |  |
| nhts.arff: row count | PASS | 1,985,822 (expected 1,985,822) |
| nhts.arff: no missing values | PASS | 0 missing |
| nhts.arff: numeric values finite | PASS | 0 non-finite |
| nhts.arff: nominal values within header | PASS |  |
| nhts.arff: no constant feature | PASS |  |
| nhts.arff: target classes | PASS | ACTIVE 0.5%, PRIVATE_VEHICLE 97.3%, PUBLIC_TRANSIT 2.2% |
| editions in order 2009 -> 2017 -> 2022 | PASS | rows per edition: {2009: 1041075, 2017: 916681, 2022: 28066} |
| categorical features within their code domains | PASS | {} |
| class shares plausible in every edition | **FAIL** | 2009: ACTIVE 0.3%, PRIVAT 98.0%, PUBLIC 1.8%; 2017: ACTIVE 0.7%, PRIVAT 96.6%, PUBLIC 2.7%; 2022: ACTIVE 1.1%, PRIVAT 97.7%, PUBLIC 1.2% |
| median speed ACTIVE < PUBLIC_TRANSIT < PRIVATE in every edition | **FAIL** | 2009: 12.0/24.0/12.0; 2017: 23.1/17.4/8.7; 2022: 6.1/20.1/17.4 |
| children (0-17) rarely drivers/workers (skip code handled) | **FAIL** | driver 89.0%, worker 88.4% |
| trip_purpose: no jump between consecutive editions (max shift < 10%) | **FAIL** | max shift 42.6% |
| education: no jump between consecutive editions (max shift < 10%) | **FAIL** | max shift 39.6% |
| no time-of-day ordering artefact (std of 1000-row mean departure hour < 1 h) | **FAIL** | std 4.10 h |
