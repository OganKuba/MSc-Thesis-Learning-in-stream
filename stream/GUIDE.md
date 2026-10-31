# Stream (Java/MOA): przewodnik po kodzie

Ta część uruchamia eksperymenty E1–E5 (klasyfikacja) i E6 (regresja) na strumieniach syntetycznych
i na ARFF-ach z `preprocessing/`. Wyniki to pliki CSV w `stream/results/`, które czyta `analysis/`.

Jeden przebieg = **blok × zbiór danych × wariant × seed**. W każdym przebiegu wykonywana jest
pętla prequential:

```
dla każdej instancji x:
    ŷ = model.predict(x)                      # najpierw test...
    detector.update(błąd, cechy)              # Level 1: ADWIN/HDDM na błędzie; Level 2: KS per cecha
    alarm, drifting = detector...
    selector.update(cechy, y, alarm, drifting)  # S1–S4
    model.train(x, y, alarm, drifting)        # ...potem trening (DA-* reagują na alarm)
    metrics.update(y, ŷ)                      # kappa, accuracy, RAM-Hours, czas
```

Uruchamianie:
```bash
bash run_experiments.sh          # master_experiments_adaptive.json → results/
bash run_regression.sh           # master_experiments_regression.json → results_regression/
bash run_smoke_tests.sh          # testy z src/test/java
```

---

## Mapa pakietów (`src/main/java/thesis/`)
```
experiments/            punkty wejścia (main) i pętla przebiegu
  config/               JSON → ExperimentConfig
  factory/              budowanie strumieni, selektorów, detektorów, modeli
  output/               zapis CSV, nagrywanie przebiegu, testy statystyczne bloku
stream/                 generatory syntetyczne MOA + szum
models/                 interfejs ModelWrapper, projekcja cech
  baseline/             HT / ARF / SRP (+ selekcja), Majority, NoChange
  driftaware/           DA-SRP, DA-ARF, wspólny rdzeń, ważność cech
selection/              S1–S4 + klasy bazowe
  ranking/              Information Gain, adaptive K (G-test + BH-FDR)
discretization/         PiD: 2-warstwowa dyskretyzacja online (potrzebna do IG)
detection/              dwupoziomowy detektor dryfu
evaluation/metrics/     kappa, accuracy, RAM-Hours, stabilność
evaluation/stats/       Friedman, Nemenyi, Wilcoxon, diagram CD
```

---

## Kolejność czytania

### Etap 1: jak uruchamia się eksperyment
1. **`experiments/master_experiments_adaptive.json`**
   - Na górze ustawienia globalne: `warmup` 1500, `window_size` 1000, `default_max_instances` 100k, seedy 1–5, 12 wątków.
   - Potem lista `blocks` od E1 do E5, a w każdym bloku `datasets` i `variants`.
   - Nazwy wariantów (np. `DA-SRP-ABC`, `ARF+S2`) to te same nazwy, które są w tabelach pracy.
2. **`experiments/config/ExperimentConfig.java`**
   - Klasy `Cfg`, `Block`, `DatasetSpec` i `VariantSpec` odpowiadają 1:1 polom w JSON (snake_case → camelCase).
   - Wartości domyślne są przy polach. Nieznany klucz w JSON kończy się błędem.
3. **`experiments/UnifiedStreamExperimentRunner.java`** (najważniejszy plik)
   - `main` → `run` → `expandWork`: tworzy listę `WorkItem` (blok × zbiór × wariant × seed).
   - `executeAll` uruchamia przebiegi na puli wątków. HDDM_W idzie przez `runSerialised`, bo MOA trzyma jego stan w polach statycznych (`usesSharedStateDetector`).
   - Wewnętrzny worker wykonuje kroki w tej kolejności: `openStream` → `collectWarmup` → `buildComponents` → `attachRecorder` → **`runPrequentialLoop`**.
     - **Warm-up:** pierwsze 1500 instancji służy tylko do inicjalizacji selektora i rankingu ważności, bez ewaluacji.
     - `buildFullFeatureRankerFromWarmup` / `updateFullFeatureRanker`: osobny ranker IG na **wszystkich** cechach. Zasila on `FeatureImportance` niezależnie od selektora.
   - `sortDeterministically`: wyniki są sortowane przed zapisem, więc CSV nie zależą od kolejności wątków.
4. **`experiments/factory/ComponentFactory.java`**: tutaj nazwa z configu staje się obiektem.
   - `buildStream`: generator syntetyczny albo ARFF.
   - `buildSelector`: S1/S2/S3/S4/brak, ze stałym K = ⌈√d⌉ albo z adaptive K.
   - `buildDetector`: Level 1 z configu (ADWIN, HDDM_A, HDDM_W, KSWIN), a Level 2 zawsze KS per cecha.
   - `buildModel`: baseline albo DA-SRP/DA-ARF w wersjach A/AB/ABC (komentarz przy `newDASRP` wyjaśnia, co włączają komponenty).

### Etap 2: dane wejściowe
5. **`stream/SyntheticStreamFactory.java`**
   - Generatory SEA, STAGGER, Hyperplane, RandomRBF, LED i `CustomFeatureDrift`, w tym wersje z wieloma dryfami.
   - `addNoiseFeatures` dokłada cechy-szum.
   - 👉 **Sprawdź z pracą:** parametry generatorów i pozycje dryfów.
6. **`models/FeatureSpace.java`**: mapuje indeks cechy na atrybut MOA; `extractFeatures` zamienia `Instance` na `double[]`.

### Etap 3: detekcja dryfu
7. **`detection/DriftDetector.java`**, **`ADWINChangeDetector`**, **`HDDMChangeDetector`**: Level 1, czyli detektory działające na strumieniu błędów 0/1.
8. **`detection/TwoLevelDriftDetector.java`** (metoda `update`):
   - **MONITOR:** Level 1 dostaje błąd, a bufor kroczący trzyma ostatnie wartości cech.
   - **Alarm Level 1:** bieżący bufor staje się *referencją*, a detektor przechodzi w fazę **COLLECT_POST**.
   - Po zebraniu `kswinWindowSize` nowych wierszy `runLevel2Localization` porównuje okno referencyjne z okienkiem po alarmie testem KS dla każdej cechy. Wynik to `lastGlobalDrift = true` i zbiór dryfujących cech.
   - Po alarmie następuje cooldown.
   - Alarm „globalny” widziany przez resztę systemu pojawia się więc **z opóźnieniem** równym oknu post-drift.
9. **`detection/PerFeatureKSWIN.java`**: `testWindows` liczy test KS dla każdej cechy z korekcją FDR. Z niego biorą się p-wartości i statystyki KS.
   - ⚠️ `KSWINSingleFeature` i `FeatureBuffers` są w kodzie, ale ścieżka Level 2 używa `testWindows` bezpośrednio. Praca (`main.tex:3339`) opisuje to inaczej.

### Etap 4: dyskretyzacja i ranking (podstawa selekcji)
10. **`discretization/`**: PiD (Partition Incremental Discretization):
    - `Layer1Histogram`: dużo równych binów, aktualizowanych online;
    - `Layer2Merger`: scala je w mniej binów do liczenia IG;
    - `FeatureDiscretizer`: obie warstwy dla jednej cechy oraz `softReset(decay)` po dryfie;
    - `PiDDiscretizer`: to samo dla wszystkich cech.
11. **`selection/ranking/`**:
    - `AbstractFrequencyRanker`: tablice zliczeń bin × klasa;
    - `InformationGainRanker`: liczy IG dla każdej cechy;
    - `AdaptiveFeatureCount`: p-wartość G-testu dla każdej cechy, a potem Benjamini–Hochberg (`selectByFDR`). Tak powstaje adaptive K, czyli liczba cech wybierana z danych, a nie stałe ⌈√d⌉.

### Etap 5: selekcja cech S1–S4
12. **`selection/FeatureSelector.java`**: interfejs (`initialize`, `update`, `getSelectedFeatures`, `filterInstance`).
13. **`selection/AbstractRankingSelector.java`**: część wspólna S1–S4: ranking na warm-upie, wybór top-K albo istotnych cech, filtrowanie instancji.
14. Kolejno:
    - **`StaticFeatureSelector`** (S1): wybór raz, na warm-upie.
    - **`AlarmTriggeredSelector`** (S2): po alarmie wygasza histogramy dryfujących cech i przelicza ranking na kolejnych `wPostDrift` wierszach.
    - **`AbstractSwapSelector`**: część wspólna S3/S4: bufor kołowy, `boundedSwap` (ograniczona liczba podmian), `minTenure`.
    - **`PeriodicSelector`** (S3): co `periodN` przelicza ranking i robi ograniczone podmiany.
    - **`DriftAwareSelector`** (S4): S3 plus kanał alarmowy, który podmienia tylko wybrane cechy, które dryfują.
    - **`NoFeatureSelection`**: używa wszystkich cech.

👉 **Sprawdź z pracą:** opis S1–S4, wartości `wPostDrift`, `periodN` i `minTenure` oraz K = ⌈√d⌉ vs adaptive K.

### Etap 6: modele
15. **`models/ModelWrapper.java`**: wspólny interfejs (`predict`, `train(x, y, alarm, drifting)`, `getCurrentSelection`, `modelByteSize`).
16. **`models/baseline/FilteredModelWrapper.java`**: klasyfikator MOA dostaje tylko cechy wybrane przez selektor (`FilteredHeaderBuilder` buduje zredukowany nagłówek). Gdy zmienia się liczba cech, model jest budowany od nowa. Na tym opierają się `HoeffdingTreeWrapper`, `ARFWrapper` i `SRPWrapper`. `MajorityClassWrapper` i `NoChangeWrapper` to naiwne baseline'y.
17. **`models/driftaware/`** (rdzeń pracy):
    - **`DriftAwareParams`**: wszystkie parametry DA-* w jednym rekordzie.
    - **`FeatureImportance`**: `importance = w1·IG + w2·stabilność KS` (0.7 / 0.3), znormalizowana.
    - **`WeightedSubspaceSampler`**: losuje podprzestrzeń cech proporcjonalnie do wag (Komponent B).
    - **`DriftAwareEnsemble`** (część wspólna DA-SRP i DA-ARF):
      - zespół drzew ARF, każde na swojej podprzestrzeni;
      - online bagging (`poisson(lambda)`);
      - **Komponent A, część wewnętrzna** (`handleIntrinsicDrift`): ADWIN dla każdego drzewa; ostrzeżenie tworzy drzewo w tle, a dryf je promuje albo resetuje drzewo;
      - po alarmie zewnętrznym wywołuje `onDriftAlarm`.
    - **`NativeDriftAwareSRP`** (DA-SRP, `handleDrift`): dla każdego learnera liczy pokrycie jego podprzestrzeni ze zbiorem *niestabilnych* dryfujących cech:
      - 0 → **KEEP**;
      - pokrycie poniżej `tau` → **SURGICAL** (podmiana tylko dryfujących cech);
      - co najmniej `tau` → **FULL** (nowa podprzestrzeń i reset).

      Komponent B to losowanie ważone ważnością, a Komponent C (`predictProba`) to głosowanie top-K ważone ważnością.
    - **`DAARFWrapper`** (DA-ARF, `onDriftAlarm`): spośród drzew, których pula cech zawiera niestabilne cechy, resetuje najsłabsze pod względem ostatniej accuracy (do `EXTERNAL_RESET_FRACTION` zespołu). Głosowanie: top-K drzew ważone rangą. `Counters` zlicza akcje.
    - **`DriftEvent`**, **`DriftActionSummary`**: zapis tego, co zrobiono po alarmie (trafia do `adaptation_events.csv`).

👉 **Sprawdź z pracą:** definicje komponentów A/B/C, próg `tau`, frakcję resetu i regułę głosowania. To najważniejsze miejsce do weryfikacji.

### Etap 7: metryki i wyniki
18. **`evaluation/metrics/`**:
    - `MetricsCollector` zbiera accuracy i kappa (okienkowe i skumulowane), `TemporalKappa`, `RAMHours`, latencję;
    - `CohenKappa` liczy kappę;
    - `FeatureStabilityRatio` mierzy stabilność wybranych cech.
19. **`experiments/output/`**:
    - `RunDetailedRecorder`: zapis przebiegu na bieżąco (okna, alarmy, selekcje, ważność, zdarzenia adaptacji, czas powrotu po dryfie);
    - `RunResult`, `RunArtifacts`: wynik jednego przebiegu;
    - `ResultCsvWriter`: `runs_raw.csv`, `master_summary.csv`, podsumowania bloków i CSV per blok (`windows.csv`, `drift_alarms.csv`, `feature_selections.csv`, `feature_importance.csv`, `recovery_time.csv`, `adaptation_events.csv`);
    - `BlockStatisticalAnalysis`: testy Friedmana, Nemenyiego i Wilcoxona, rangi i diagram CD (`stat_tests/`).
20. **`evaluation/stats/`**: implementacje tych testów.

### Etap 8: E6, regresja
21. **`experiments/RegressionExperimentRunner.java`**: osobny, niezależny runner. FIMT-DD, ARF-Reg, SRP-Reg i średnia krocząca na 2 hiperpłaszczyznach i 2 zbiorach rzeczywistych. ARF-Reg+S1 używa G-testu z BH-FDR na zdyskretyzowanym targecie. Metryki: RMSE, MAE, R², RRSE.

### Etap 9: testy
22. **`src/test/java/...SmokeTest`**: krótkie testy każdego komponentu. Dobre jako przykłady użycia klas.

---

## Checklista „kod vs praca”
- [ ] Pętla prequential (kolejność predict → detektor → selektor → train) i warm-up 1500
- [ ] Dwupoziomowa detekcja, opóźnienie alarmu i `KSWINSingleFeature` (`main.tex:3339`)
- [ ] PiD i IG, adaptive K (G-test + BH-FDR, `q = 0.10`)
- [ ] S1–S4: opisy i parametry
- [ ] DA-SRP: KEEP/SURGICAL/FULL, `tau`, komponenty A/B/C
- [ ] DA-ARF: reset najsłabszych drzew, frakcja resetu, głosowanie top-K
- [ ] Ważność = 0.7·IG + 0.3·KS
- [ ] Metryki (kappa, temporal kappa, RAM-Hours, recovery) i testy statystyczne (α = 0.05)
- [ ] Bloki E1–E5 w JSON odpowiadają tabelom w pracy (zbiory, warianty, 5 seedów, 100k instancji)
