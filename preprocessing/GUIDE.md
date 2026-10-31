# Preprocessing: przewodnik po kodzie

Ta część zamienia surowe dane (Yahoo Finance, NYC Taxi, NHTS) na pliki ARFF dla Javy/MOA.
Na każdy zbiór danych przypada ten sam schemat **raw → CSV z cechami → ARFF**.

```
download / load     →  features.py            →  build_stream.py        →  stream/ (Java)
(surowe pliki)          (CSV z cechami i targetem)  (ARFF: cechy + klasa)
```

Uruchamianie (z katalogu `preprocessing/`, przez `.venv`):

```bash
python -m run_all                 # wszystkie kroki offline (bez pobierania)
python -m yahoo_finance.download  # pobieranie danych osobno (wynik nie jest reprodukowalny 1:1)
python -m nhts.features           # pojedynczy krok
```

---

## Kolejność czytania

### 1. `config.py` (wspólne stałe)
Zacznij tutaj, bo wszystko inne się do niego odwołuje.
- **Ścieżki:** `YAHOO_*`, `NYC_*`, `NHTS_*` są bezwzględne.
  - Yahoo i NYC trzymają dane we własnym `<dataset>/data/`, a NHTS w `preprocessing/data/`. To historyczny układ, zachowany, bo Java i `analysis` mają te ścieżki wpisane na sztywno.
- **Yahoo:** `YAHOO_TICKERS`, zakres dat `2015-01-01 … 2025-01-01`, interwał dzienny.
- **NYC:** `NYC_ZONES` (wybrane strefy TLC) i `ZONE_TYPE` (0 = manhattan_core, 1 = airport, 2 = residential, 3 = suburban), lata 2022–2024.
- **NHTS:** edycje 2009/2017/2022 i kody środków transportu: `PRIVATE_VEHICLE` (1–7), `TRANSIT` (10–16), `ACTIVE` (17–19).

👉 **Sprawdź z pracą:** listę tickerów, stref, lat i grup kodów NHTS (rozdział o zbiorach danych).

### 2. `common/` (narzędzia wspólne)
- **`common/io.py`** zawiera `require_file()`, który rzuca czytelny błąd, gdy brakuje pliku wejściowego, i podpowiada, który krok uruchomić.
- **`common/arff.py`** ma dwa writery:
  - `dataframe_to_arff()` dla klasyfikacji. Target trafia na koniec, kolumny tekstowe, bool i category oraz target stają się `NOMINAL` (wartości posortowane), reszta `NUMERIC`, braki to `?`.
  - `write_numeric_arff()` dla regresji (E6), gdzie wszystko jest `NUMERIC`.
  - Oba writery celowo formatują liczby inaczej (`.10g` vs `repr`). Nie łącz ich, bo zmieniłoby to bajty w ARFF.

### 3. Yahoo Finance (`yahoo_finance/`)
1. **`download.py`** pobiera OHLCV przez `yfinance` dla każdego tickera i zapisuje surowe CSV.
2. **`features.py`** liczy cechy dla każdego tickera osobno:
   - **trend:** `SMA_5`, `SMA_20`, `EMA_12`, `EMA_26`, `MACD`;
   - **oscylatory i zmienność:** `RSI_14`, `Stoch_K`, `Stoch_D`, `BB_width`, `ATR_14`, `Momentum_10`;
   - **wolumen:** `OBV`, `Volume_zscore`;
   - **zwroty:** `daily_return`, `log_return`, `volatility_20`;
   - **target** (`_add_target`): zwrot z następnego dnia `next_return`:
     - `UP`, gdy `> +0.5%`;
     - `DOWN`, gdy `< -0.5%`;
     - `NEUTRAL` w pozostałych przypadkach.
   - Pierwsze 26 wierszy (`_WARMUP_ROWS`, najdłuższe okno to EMA_26) jest odrzucanych.
   - Na końcu sortowanie po `Date, Ticker`, czyli przeplatanie tickerów w czasie.
3. **`build_stream.py`** usuwa `Date` i `Ticker` i zapisuje `yahoo_finance.arff`.

👉 **Sprawdź z pracą:** progi ±0.5%, listę wskaźników i to, że strumień to wszystkie tickery posortowane po dacie.

### 4. NYC Taxi (`nyc_taxi/`)
1. **`download.py`** pobiera miesięczne pliki parquet TLC (Yellow Taxi).
2. **`aggregate.py`** dla każdego pliku:
   - filtruje przejazdy: dystans 0.1–100 mil, opłata 1–500 $, tylko strefy z `NYC_ZONES`;
   - agreguje do **(strefa, godzina)**: `trip_count`, średni dystans, opłata, napiwek itd.
3. **`features.py`**:
   - **czas:** godzina, dzień tygodnia, `is_weekend`, `is_holiday` (stała lista świąt USA);
   - **historia popytu:** `trip_count_lag1/2`, `rolling_mean_4h/12h/24h`, `rolling_std_24h` oraz `delta_trip_count`;
   - **strefa:** `ZONE_TYPE` i średnia sąsiednich stref (`_neighbor_average_pivot`);
   - **target** (`_add_target`): `HIGH`, gdy `trip_count` jest powyżej rosnącej mediany *przeszłych* godzin danej strefy (`shift(1)`, więc bez przecieku), a w przeciwnym razie `LOW`;
   - pierwsze 24 wiersze każdej strefy są odrzucane.
4. **`build_stream.py`** usuwa `timestamp`, `zone_id`, `trip_count` i `delta_trip_count` (ostatnie dwie zdradzałyby target), a potem zapisuje `nyc_taxi.arff`.

👉 **Sprawdź z pracą:** filtry, definicję `HIGH`/`LOW` (rosnąca mediana przeszłości) oraz to, które kolumny są wyrzucane przed ARFF.

### 5. NHTS (`nhts/`)
1. **`load.py`** dla każdej edycji wczytuje pliki trip, person i household:
   - wybiera kolumny `TRIP_COLS`, `PERSON_COLS`, `HH_COLS`;
   - łączy je po `houseid` i `personid`;
   - w edycji 2009 zmienia nazwy (`whytrp1s → trippurp`, `trvl_min → trvlcmin`);
   - wynik zapisuje do `nhts_joined.csv`.
   - ⚠️ **Tabela pojazdów (`vehpub`) nie jest wczytywana.** Praca (`main.tex:2659`) mówi inaczej.
2. **`features.py`** (`add_features` wywołuje kroki po kolei):
   - `_clean_numeric_columns`: kody braków `-1/-7/-8/-9` zamienia na NaN;
   - `_add_target`: `trptrans` mapuje na `PRIVATE_VEHICLE`, `PUBLIC_TRANSIT` lub `ACTIVE` (`mode_target`); pozostałe kody odpadają;
   - `_add_trip_features`, `_add_person_features`, `_add_household_features`, `_add_derived_features` liczą m.in. grupy wieku, cel podróży (`whyto`), liczbę pojazdów na osobę;
   - `_impute` uzupełnia braki medianą lub modą;
   - `_sort_chronologically` sortuje po `tdaydate`, `strttime`;
   - `_add_edition_boundary` oznacza wiersz, od którego zaczyna się nowa edycja, czyli naturalny dryf.
   - ⚠️ **Cele podróży z 2009 zapisane tekstem** (np. `HBSHOP`) nie są mapowane: stają się NaN, a potem dostają medianę. Tak powstały istniejące wyniki.
3. **`build_stream.py`** usuwa `edition_boundary` i zapisuje `nhts.arff`.

👉 **Sprawdź z pracą:** grupy celu `mode_target`, listę cech, imputację, opis sortowania i dryfu między edycjami, `vehpub` oraz cele podróży z 2009.

### 6. `build_regression_arff.py` (E6)
- Robi dwa ARFF-y regresyjne z istniejących CSV z cechami:
  - **NYC:** target `trip_count`, cechy `NYC_REG_FEATURES`;
  - **Yahoo:** target to zwrot z następnego dnia, a z cech usuwane są `Date`, `Ticker` i klasowy `target`.
- Korzysta z `write_numeric_arff`.

### 7. `run_all.py`
Lista `STEPS` w poprawnej kolejności: Yahoo, potem NYC, NHTS i na końcu regresja. Czytaj ją jako mapę zależności między krokami.

---

## Pliki wynikowe (czyta je Java)
| Zbiór | ARFF | Klasa |
|---|---|---|
| Yahoo | `yahoo_finance/data/arff/yahoo_finance.arff` | `target` (UP/DOWN/NEUTRAL) |
| NYC | `nyc_taxi/data/arff/nyc_taxi.arff` | `demand_level` (HIGH/LOW) |
| NHTS | `data/arff/nhts.arff` | `mode_target` (3 klasy) |
| E6 | `yahoo_finance_reg.arff`, `nyc_taxi_reg.arff` | liczbowy |

## Checklista „kod vs praca”
- [ ] Tickery, zakres dat i progi ±0.5% (Yahoo)
- [ ] Strefy, typy stref, filtry przejazdów i definicja `HIGH`/`LOW` (NYC)
- [ ] Edycje, grupy kodów, cechy i imputacja (NHTS); poprawić `vehpub`
- [ ] Kolumny usuwane przed ARFF (żadnego przecieku targetu)
- [ ] Targety w E6
