# Analysis: przewodnik po kodzie

Ta część czyta CSV wygenerowane przez `stream/` i robi z nich **tabele LaTeX** i **wykresy PDF** do pracy.
Testy statystyczne liczy tutaj (`tables/hypothesis.py`: Wilcoxon + Holm dla hipotez, Friedman w
rodzinach modeli; `tables/cd.py`: diagramy CD z Nemenyim po istotnym Friedmanie). Java nie liczy już testów.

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

## Gdzie to sprawdzić w pracy
Numery stron pochodzą z obecnego `main.pdf` (odczytane z `main.aux`). Tabele z Dodatku C mają w PDF-ie numerację 3.x.

**Metodologia** (definicje, które kod analizy musi realizować):
- Metryki (kappa, temporal kappa, RAM-Hours, recovery): §3.14.2 *Performance Metrics*, s. 105
- Testy statystyczne i diagram CD: §3.14.4 *Statistical Analysis*, s. 107
- Indeksy cech na wykresach ważności (`arff_attribute_names`, `NOISE_FEATURES`): Dodatek A.4–A.5, Tab. 1.3–1.6, s. 181–186

**Rozdział 4 i Dodatek C: artefakt → numer w pracy → generator.**
Tabele `hypothesis_tests`, `friedman` i `avg_ranks` powstają w `tables/hypothesis.py`, diagramy CD w `tables/cd.py` (oba wywoływane z `experiments/eN.py`), tabele `cumulative_*` w `experiments/cumulative.py`, a wykresy przez funkcje z `plots/*` wywoływane w `experiments/eN.py`. Tabele `nemenyi_*` i `wilcoxon_*` (wszystkie pary) oraz `tab_e1_mean_windowed_kappa` już nie powstają; zastąpiły je `hypothesis_tests`, diagramy CD i `tab_e1_baselines` (kappa w nim to już średnia po pełnych oknach).

| Blok | Sekcja (strona) | Tabele | Rysunki | Generator |
|---|---|---|---|---|
| E1 | §4.1 (113–123), C.1 (188–192) | 4.1 `tab_e1_baselines` · 4.2 `temporal_kappa` · 4.3 `recovery` · 4.4 `resources` · 4.5 `friedman` · C: 3.1 `accuracy`, `hypothesis_tests`, 3.5–3.6 `cumulative_*` | 4.1–4.2 `e1_kappa_timeseries_*` · 4.3 `e1_drift_alarm_counts` · 4.4 `e1_recovery_depth` · 4.5 `e1_feature_importance_heatmap` · 4.6 `e1_feature_importance_warmup` ⚠️ | `experiments/e1.py`; 4.6 to skrypt w folderze pracy |
| E2 | §4.2 (124–134), C.2 (193–197) | 4.6 `resources` · 4.7 `stability` · 4.8 `drift_response` · 4.9 `temporal_kappa` · 4.10 `friedman` · C: 3.7 `kappa`, 3.8 `accuracy`, 3.9 `delta_vs_raw`, `hypothesis_tests`, 3.12–3.13 `cumulative_*` | 4.7 `e2_kappa_heatmap` · 4.8 `e2_adaptive_vs_static` · 4.9 `e2_kappa_timeseries_*` · 4.10 `e2_feature_importance_heatmap` · 4.11–4.12 `e2_selection_timeline_*` · 4.13 `e2_recovery_depth` | `experiments/e2.py` |
| E3 | §4.3 (135–145), C.3 (198–202) | 4.11 `ablation` · 4.12 `ablation_deltas` · 4.13 `temporal_kappa` · 4.14 `resources` · 4.15 `friedman` · 4.16 `avg_ranks_kappa` · C: 3.14 `accuracy`, 3.15 `adaptation_actions`, `hypothesis_tests`, 3.18–3.19 `cumulative_*` | 4.14 `e3_ablation_bar` · 4.15–4.16 `e3_kappa_timeseries_*` · 4.17 `e3_action_vs_overlap` · 4.18 `e3_importance_evolution_*` | `experiments/e3.py` |
| E4 | §4.4 (146–153), C.4 (203–204) | 4.17 `kappa` · 4.18 `dynamics_sensitivity` · 4.19 `adaptation_actions` · 4.20 `temporal_kappa` · 4.21 `resources` · 4.22 `friedman` · 4.23 `avg_ranks` · `hypothesis_tests` · C: 3.20 `accuracy`, 3.21–3.22 `cumulative_*` | 4.19 `e4_kappa_by_dynamics` · 4.20 `e4_kappa_timeseries_*` · 4.21 `e4_drift_alarm_counts` · 4.22 `e4_adaptation_actions` · 4.23 `e4_recovery_depth` | `experiments/e4.py` |
| E5 | §4.5 (153–163), C.5 (204–207) | 4.26 `kappa` · 4.27 `detector_ranking` · 4.28 `alarm_effectiveness` · 4.29 `temporal_kappa` · 4.30 `resources` · 4.31 `friedman` · 4.32 `avg_ranks` · C: 3.23 `accuracy`, `hypothesis_tests`, 3.26–3.27 `cumulative_*` | 4.24 `e5_kappa_heatmap` · 4.25 `e5_drift_alarm_counts` + `e5_alarms_vs_kappa` · 4.26 `e5_alarm_effectiveness` · 4.27–4.28 `e5_kappa_timeseries_*` · 4.29 `e5_alarm_effect_timeline_SEA-HiDyn` · 4.30 `e5_recovery_depth` | `experiments/e5.py` |
| E6 | §4.6 (164–166) | 4.33 `tab_e6_regression` | 4.31 `e6_regression_r2` | `experiments/e6_regression.py` |
| Cross | §4.7 (167–172), C.6 (208–209) | 4.34 `tab_cross_best_methods` · C: 3.28 `tab_cross_resource_vs_kappa` | 4.32 `cross_pareto_front` · 4.33 `cross_synthetic_vs_real` | `experiments/cross.py` |

Krótkie nazwy tabel w kolumnie „Tabele” rozwijają się do `tab_<blok>_<nazwa>`, np. `tab_e2_stability`.

---

## Kolejność czytania

### 1. `pipeline.py` i `__main__.py` (punkt wejścia)
- `STEPS = [e1, e2, e3, e4, e5, cross, cumulative, e6_regression]`; każdy moduł ma funkcję `run()`.
- `clean_outputs()` przed startem usuwa stare `.pdf`, `.png`, `.svg`, `.tex` i `.csv` z katalogów wyjściowych.

### 2. `config.py` (wszystkie ustawienia w jednym miejscu)
- **Ścieżki:** `RESULTS_DIR`, `REGRESSION_DIR`, `OUTPUT_DIR` (zmienna `ANALYSIS_OUT`), `ARFF_FILES` (do nazw cech).
- **Kolejność:** `DATASET_ORDER`, `VARIANT_ORDER_BY_BLOCK`, czyli kolejność wierszy i kolumn w tabelach.
- **Dryfy:** `DRIFT_POINTS_BY_BLOCK` (pionowe linie na wykresach) i `NOISE_FEATURES` (które cechy są szumem).
- **Filtry:**
  - `SATURATED_DATASETS_BY_BLOCK`: zbiory, na których wszystkie metody mają ~100%, są pomijane w części tabel;
  - `PER_DATASET_FIGURES`: które wykresy per zbiór danych powstają.
- **Testy:** `FAMILIES_BY_BLOCK` (rodziny modeli), `CD_DIAGRAM_METRICS`; testy jednostkowe są w `analysis/tests` (`python -m pytest analysis/tests -q`).
- **Styl:** `PALETTE`, `PLOT_RC`, skala RAM-Hours (`RAMH_SCALE` = 1e-6 GB·h).

👉 **Sprawdź z pracą:** pozycje dryfów, listę „nasyconych” zbiorów i to, że jednostka RAM-Hours zgadza się z podpisami.

### 3. `loaders.py` (wczytywanie)
- `load_block(block)` zwraca słownik `{summary, windows, drift_alarms, feature_selections, feature_importance, recovery_time, adaptation_events}`.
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
- **`cd.py`:**
  - `write_cd_diagrams`: diagram CD (Nemenyi po istotnym Friedmanie) dla każdej rodziny modeli i metryki z `CD_DIAGRAM_METRICS`, na tych samych średnich per zbiór co `hypothesis.friedman_family`.

### 6. `plots/` (generyczne wykresy)
- **`bars.py`:** słupki metryk z odchyleniem standardowym, wykres recovery, scatter wariantów.
- **`timeseries.py`:** kappa w czasie (okna), oś czasu selekcji cech, nałożenie alarmów na spadki jakości.
- **`alarms.py`:** liczba alarmów, oś czasu alarmów, skuteczność alarmów.
- **`adaptation.py`:** akcje DA-SRP i DA-ARF (KEEP/SURGICAL/FULL) jako słupki i osie czasu.
- **`importance.py`:** heatmapa i ewolucja ważności cech.

### 7. `experiments/` (jeden plik na rozdział wyników)
Każdy plik ma `run()`, który wczytuje blok i wywołuje tabele oraz wykresy. Czytaj w tej kolejności:
- **`e1.py`** (baseline'y, S1): tabele metryk, `resource_table` (zasoby HT/ARF/SRP z S1 i bez), `recovery_table`.
- **`e2.py`** (S1 vs S2–S4):
  - `delta_vs_raw_table`: zysk względem modelu bez selekcji;
  - `stability_table`: stabilność wybranych cech;
  - `drift_response_table`;
  - heatmapa kappy i oś czasu selekcji.
- **`e3.py`** (ablacja DA-SRP/DA-ARF A/AB/ABC): `ablation_tables` (z różnicami między wariantami, lista `DELTA_COMPARISONS`) oraz liczby zdarzeń adaptacji.
- **`e4.py`** (dynamika Low vs HiDyn): `dynamics_sensitivity_table`, kappa w zależności od dynamiki.
- **`e5.py`** (detektory): `detector_ranking_table`, heatmapa i skuteczność alarmów.
- **`cross.py`** (synteza wszystkich bloków):
  - `table_best_methods`: najlepsza metoda dla każdego zbioru;
  - `table_resource_vs_kappa`: średnie po wspólnych zbiorach (`common_scope`), każdy przebieg (zbiór, wariant) liczony raz (`dedupe_runs`);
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
(tabele Nemenyiego i Wilcoxona wszystkich par zostały usunięte). Możesz je wyłączyć w
`config.PER_DATASET_FIGURES` albo usunąć.

## Checklista „kod vs praca”
- [ ] Każda tabela i rysunek z pracy ma swój generator; podpisy się zgadzają (mapa powyżej)
- [ ] Pogrubienia „najlepszy wynik” są liczone tak, jak opisuje tekst (podpisy tabel w rozdz. 4 i dodatku C)
- [ ] Pozycje dryfów na wykresach odpowiadają generatorom z `stream/`: Tab. 3.8 (s. 71)
- [ ] Definicje RAM-Hours/100k, alarmu użytecznego i recovery: §3.14.2 (s. 105) vs `common/aggregate.py`
- [ ] Testy statystyczne (α, które metryki, diagram CD): §3.14.4 (s. 107) vs `tables/hypothesis.py`, `tables/cd.py`
- [ ] Nazwy cech na wykresach ważności: Tab. 1.3–1.6 (s. 184–186)
- [ ] Rys. 4.6 (`e1_feature_importance_warmup`) nie jest generowany przez pipeline; sprawdź skrypt w folderze pracy
