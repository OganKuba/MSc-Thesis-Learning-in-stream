# Analysis: przewodnik po kodzie

Ta część czyta CSV wygenerowane przez `stream/` i robi z nich **tabele LaTeX** i **wykresy PDF** do pracy.
Niczego nie liczy od nowa na danych: statystyki (Friedman, Nemenyi, Wilcoxon) przychodzą
gotowe z Javy (`stat_tests/`). Python je tylko formatuje i rysuje.

```
stream/results/E1..E5/*.csv  ─┐
stream/results/master_summary.csv ─┼→ loaders → experiments/eN.py → tables/* + plots/* → results/tables, results/figures
stream/results_regression/   ─┘
```

Uruchamianie (z katalogu głównego repo, przez `analysis/.venv`):
```bash
python -m analysis                                # wszystko
ANALYSIS_OUT=/tmp/out python -m analysis          # do innego katalogu (np. do porównań)
```

---

## Kolejność czytania

### 1. `pipeline.py` i `__main__.py` (punkt wejścia)
- `STEPS = [e1, e2, e3, e4, e5, cross, cumulative, mean_windowed_kappa, e6_regression]`; każdy moduł ma funkcję `run()`.
- `clean_outputs()` przed startem usuwa stare `.pdf`, `.png`, `.svg` i `.tex` z katalogów wyjściowych.

### 2. `config.py` (wszystkie ustawienia w jednym miejscu)
- **Ścieżki:** `RESULTS_DIR`, `REGRESSION_DIR`, `OUTPUT_DIR` (zmienna `ANALYSIS_OUT`), `ARFF_FILES` (do nazw cech).
- **Kolejność:** `DATASET_ORDER`, `VARIANT_ORDER_BY_BLOCK`, czyli kolejność wierszy i kolumn w tabelach.
- **Dryfy:** `DRIFT_POINTS_BY_BLOCK` (pionowe linie na wykresach) i `NOISE_FEATURES` (które cechy są szumem).
- **Filtry:**
  - `SATURATED_DATASETS_BY_BLOCK`: zbiory, na których wszystkie metody mają ~100%, są pomijane w części tabel;
  - `PER_DATASET_FIGURES`: które wykresy per zbiór danych powstają.
- **Testy:** `STAT_METRICS`, `RANK_TABLE_METRICS`, `CD_DIAGRAM_METRICS`.
- **Styl:** `PALETTE`, `PLOT_RC`, skala RAM-Hours (`RAMH_SCALE` = 1e-6 GB·h).

👉 **Sprawdź z pracą:** pozycje dryfów, listę „nasyconych” zbiorów i to, że jednostka RAM-Hours zgadza się z podpisami.

### 3. `loaders.py` (wczytywanie)
- `load_block(block)` zwraca słownik `{summary, windows, drift_alarms, feature_selections, feature_importance, recovery_time, adaptation_events, stat_tests}`.
- `load_master_summary()` wczytuje `master_summary.csv`.
- `parse_pipe` / `parse_pipe_int` rozbijają listy zapisane w CSV jako `a|b|c`.
- Brakujący lub pusty plik daje ostrzeżenie i `None`, a nie błąd.

### 4. `common/` (narzędzia)
- **`ordering.py`:**
  - `ordered_datasets` / `ordered_variants`: kolejność zgodna z configiem;
  - `drop_saturated`: pomija nasycone zbiory;
  - `metric_pivot`: tabela zbiór × wariant dla wybranej metryki (najczęściej używana funkcja).
- **`latex.py`:**
  - `df_to_booktabs` tworzy tabelę booktabs i pogrubia najlepszy wynik w wierszu;
  - `write_table` / `write_df_table` zapisują `.tex` z `caption` i `label`;
  - tabele z co najmniej 9 kolumnami (`WIDE_TABLE_COLUMNS`) są automatycznie owijane w `\adjustbox`.
- **`figures.py`:** `setup_style`, `save_fig`, `add_drift_lines` (linie dryfów), helpery legend.
- **`aggregate.py`:** obliczenia pomocnicze na danych:
  - `ramh_per_100k` (RAM-Hours na 100 tys. instancji);
  - `alarms_per_run`, `alarm_delta` (czy alarm był „użyteczny”, próg `ALARM_USEFUL_DELTA`);
  - `recovery_table`, `adaptation_summary`, `feature_selection_summary`.

👉 **Sprawdź z pracą:** definicje „alarm użyteczny” i RAM-Hours na 100k. To definicje, które praca powinna opisywać tak samo.

### 5. `tables/` (generyczne tabele, wspólne dla bloków)
- **`metrics.py`:**
  - `metric_table`: kappa, accuracy, temporal kappa dla danego bloku;
  - `resource_table`: RAM-Hours, czas, rozmiar modelu;
  - `adaptation_actions_table`, `alarm_effectiveness_table`.
- **`stats.py`:**
  - `write_stat_tables` robi naraz tabele Friedmana, rang, Wilcoxona i Nemenyiego dla bloku;
  - `export_cd_diagrams` eksportuje diagramy CD.

### 6. `plots/` (generyczne wykresy)
- **`bars.py`:** słupki metryk z odchyleniem standardowym, wykres recovery, scatter wariantów.
- **`timeseries.py`:** kappa w czasie (okna), oś czasu selekcji cech, nałożenie alarmów na spadki jakości.
- **`alarms.py`:** liczba alarmów, oś czasu alarmów, skuteczność alarmów.
- **`adaptation.py`:** akcje DA-SRP i DA-ARF (KEEP/SURGICAL/FULL) jako słupki i osie czasu.
- **`importance.py`:** heatmapa i ewolucja ważności cech.

### 7. `experiments/` (jeden plik na rozdział wyników)
Każdy plik ma `run()`, który wczytuje blok i wywołuje tabele oraz wykresy. Czytaj w tej kolejności:
- **`e1.py`** (baseline'y, S1): tabele metryk, `resource_table` (zasoby HT/ARF/SRP z S1 i bez), `recovery_table`.
- **`mean_windowed_kappa.py`** (E1): średnia kappa okienkowa ± odchylenie po seedach.
- **`e2.py`** (S1 vs S2–S4):
  - `delta_vs_raw_table`: zysk względem modelu bez selekcji;
  - `stability_table`: stabilność wybranych cech;
  - `drift_response_table`;
  - heatmapa kappy i oś czasu selekcji.
- **`e3.py`** (ablacja DA-SRP/DA-ARF A/AB/ABC): `ablation_tables` (z różnicami między wariantami, lista `DELTA_COMPARISONS`) oraz liczby zdarzeń adaptacji.
- **`e4.py`** (dynamika Low vs HiDyn): `dynamics_sensitivity_table`, kappa w zależności od dynamiki.
- **`e5.py`** (detektory): `detector_ranking_table`, heatmapa i skuteczność alarmów.
- **`cross.py`** (synteza wszystkich bloków):
  - `table_best_methods`: najlepsza metoda dla każdego typu zbioru;
  - `table_resource_vs_kappa`;
  - wykres Pareto zasoby–kappa, porównanie strumieni syntetycznych i rzeczywistych.
- **`cumulative.py`** (dodatek): kappa i accuracy skumulowane dla całego strumienia w każdym bloku.
- **`e6_regression.py`:** tabela regresji i wykres R².

👉 **Sprawdź z pracą:** dla każdej tabeli `\input{...}` znajdź w `experiments/` plik, który ją zapisuje (`grep -rn "tab_e3_ablation" analysis/`), i porównaj podpis oraz to, co jest pogrubiane, z tekstem.

---

## Jak znaleźć kod danego artefaktu z pracy
```bash
grep -rn "tab_e2_stability\|e3_kappa_timeseries" analysis/ --include=*.py
```
Nazwa pliku `.tex` / `.pdf` jest w kodzie dosłownie albo jako `f"{block.lower()}_..."`.

## Wygenerowane, ale nieużywane w pracy
Lista jest w podsumowaniu refaktoru: część wykresów E3 i timeline'ów, `cross_rq_summary`, `tab_e1/e2_avg_ranks_kappa`
oraz tabele Nemenyiego i Wilcoxona dla `kappa_temporal` i `recovery_time`. Ich kod jest zachowany. Możesz je wyłączyć w
`config.PER_DATASET_FIGURES` albo usunąć.

## Checklista „kod vs praca”
- [ ] Każda tabela i rysunek z pracy ma swój generator; podpisy się zgadzają
- [ ] Pogrubienia „najlepszy wynik” są liczone tak, jak opisuje tekst
- [ ] Pozycje dryfów na wykresach odpowiadają generatorom z `stream/`
- [ ] Definicje: RAM-Hours/100k, alarm użyteczny, recovery
- [ ] Testy statystyczne: α, które metryki i jak czytać diagram CD
