# Znalezione błędy i rozbieżności

Rejestr problemów wykrytych podczas refaktoru i weryfikacji kodu względem pracy (`main.tex`).
Dla każdego problemu: opis, dowód, decyzja, co trzeba zmienić i co trzeba przeliczyć.

**Statusy:** 🔴 do zrobienia · 🟡 decyzja otwarta · 🟢 zrobione

| ID | Obszar | Problem | Wpływ na wyniki | Decyzja | Status |
|---|---|---|---|---|---|
| D1 | NYC Taxi | `ZONE_NEIGHBORS` nie jest sąsiedztwem geograficznym | tak (NYCTaxi w E1, E3, E6) | poprawić dane | 🔴 |
| D2 | NYC Taxi | Złe nazwy 7 stref w komentarzach `config.py` | nie | poprawić razem z D1 | 🔴 |
| D3 | NYC Taxi | `neighbor_avg_demand` używa popytu z tej samej godziny `t` | tak (szczególnie E6) | do decyzji przy D1 | 🟡 |
| D4 | NYC Taxi | `ZONE_TYPE`: kategorie umowne | nie | do decyzji przy D1 | 🟡 |
| D10 | NYC Taxi | Brak wierszy dla godzin bez kursów → lagi/okna/mediana liczone po wierszach, nie po godzinach (5 stref ma 58–83% brakujących godzin) | **tak, krytyczne** (NYC E1, E3, E6) | do poprawy razem z D1 | 🔴 |
| D11 | NYC Taxi | Drobne: DST, `hour_since_midnight` = godzina, `avg_tip_pct` zaniżony przez gotówkę | małe | opcjonalnie | 🟡 |
| D12 | NYC Taxi | `trip_count` liczony po filtrach jakości rekordu (dystans, opłata, czas) zamiast z wszystkich odbiorów | małe (2–4% kursów) | poprawić razem z D10 | 🔴 |
| D5 | NHTS | `trip_purpose` dla edycji 2009 źle zakodowany lub imputowany | tak (NHTS w E1, E3) | otwarta | 🟡 |
| D6 | NHTS | **Target `mode_target` źle zakodowany**: kody `TRPTRANS` znaczą co innego w każdej edycji | **tak, krytyczne** (NHTS w E1, E3) | do poprawy | 🔴 |
| D7 | Yahoo (i NYC) | Przeciek etykiet między wierszami z tej samej daty/godziny w strumieniu | **tak** (Yahoo E1, E3, E6; NYC E1, E3) | do decyzji | 🟡 |
| D8 | Yahoo | `Close` nie uwzględnia dywidend → sztuczne spadki w dniu ex-dividend | małe (~0,9% wierszy) | do decyzji | 🟡 |
| D9 | Yahoo | Cechy cenowe w jednostkach absolutnych (różne skale między tickerami) + OBV skumulowany (trend) | prawdopodobnie tak (Yahoo E1, E3) | opcjonalnie razem z D7 | 🟡 |
| T3 | Yahoo, tekst | Wybór tickerów = dzisiejsze duże spółki (survivorship bias); brak wzmianki w ograniczeniach | nie | dopisać w §3.16.1 | 🔴 |
| C1 | Preprocessing | `common/arff.py`: kruche przypadki brzegowe (nominal float, `pd.NA`, brak cytowania wartości) | nie (dziś nie występują) | poprawić później | 🔴 |
| T1 | NHTS, tekst | Praca mówi o dołączeniu `vehpub`, kod tego nie robi | nie | poprawić tekst | 🔴 |
| T2 | Stream, tekst | Opis `PerFeatureKSWIN`/`KSWINSingleFeature` niezgodny z kodem | nie | poprawić tekst | 🔴 |
| A1 | Analysis | Rys. 4.6 (`e1_feature_importance_warmup`) poza pipeline | nie | otwarta | 🟡 |
| A2 | Analysis | `e5_alarm_effectiveness.pdf` niedeterministyczny (jitter) | nie (tylko wygląd) | otwarta | 🟡 |
| A3 | Analysis | Artefakty generowane, ale nieużywane w pracy | nie | otwarta | 🟡 |

---

## D1. NYC Taxi: sąsiedztwo stref nie jest geograficzne 🔴

**Opis.** `preprocessing/config.py` → `ZONE_NEIGHBORS` (wprowadzone w commicie `932523c`). Cecha `neighbor_avg_demand`
(`nyc_taxi/features.py`, `_neighbor_average_pivot`) to średni `trip_count` stref z tej listy. Lista wygląda na zbudowaną
według błędnych nazw stref (D2), więc łączy strefy odległe od siebie.

**Dowód** (nazwy według oficjalnego `taxi_zone_lookup.csv` TLC):

| Strefa | „Sąsiedzi” w kodzie | Problem |
|---|---|---|
| 161 Midtown Center | 163, 170, 230, **119 Highbridge (Bronx)** | Bronx nie graniczy z Midtown |
| 163 Midtown North | 161, 170, 230, **37 Bushwick South (Brooklyn)**, **114 Greenwich Village South** | Brooklyn i dolny Manhattan |
| 119 Highbridge (Bronx) | 42, **62 Crown Heights S. (Brooklyn)**, **161 Midtown**, **100 Garment**, **148 LES** | prawie nic nie sąsiaduje |
| 132 JFK ↔ 138 LaGuardia | siebie nawzajem | ok. 15 km, nie graniczą |

**Rozbieżność z pracą:**
- `main.tex:2622` mówi o *„average demand of geographically neighbouring zones”*;
- `main.tex:2849–2851` mówi o *„demand of nearby regions”*;
- Tab. 3.6 (s. 69) ma wiersz *„Spatial context … neighbouring-zone avg demand”*.

**Decyzja:** poprawić dane, bo samochody się nie teleportują.

**Poprawka (plan):**
1. Pobrać oficjalny shapefile stref TLC (`taxi_zones.zip`) i zapisać go w `preprocessing/nyc_taxi/data/raw/`.
2. Policzyć sąsiedztwo: strefy, których poligony się stykają (`touches` / wspólna granica). Wynik zapisać jako stały słownik w `config.py`, wygenerowany skryptem, żeby był odtwarzalny.
   - Potrzebny jest `geopandas` albo `shapely` z `pyshp`. Trzeba je dopisać do `preprocessing/requirements.txt`.
3. **Problem:** wśród 20 wybranych stref wiele nie ma żadnego sąsiada (np. JFK, LaGuardia, Bushwick, Highbridge). Rekomendowane rozwiązanie:
   - sąsiedztwo liczyć na **pełnej mapie** (wszystkie około 263 strefy);
   - `nyc_taxi/aggregate.py` agreguje popyt także w strefach sąsiednich, a nie tylko w `NYC_ZONES`;
   - wiersze strumienia nadal dotyczą tylko 20 stref, a `neighbor_avg_demand` to średnia ze wszystkich prawdziwych sąsiadów.
   - Surowe pliki są lokalnie: 36 plików `yellow_tripdata_2022-01 … 2024-12.parquet` w `nyc_taxi/data/raw/nyc_taxi/`, więc nie trzeba niczego pobierać ponownie.
   - Alternatywa: sąsiedztwo tylko w obrębie 20 stref. Jest prostsza, ale część stref dostanie NaN, imputowany potem medianą.
4. Lotniska: przy podejściu z pełną mapą dostaną swoich prawdziwych sąsiadów (np. JFK – Jamaica Bay, South Jamaica). Nie trzeba ich obsługiwać osobno.

**Co wymaga:**
- **Preprocessing:** nowe `nyc_taxi_aggregated.csv`, `nyc_taxi_features.csv`, `nyc_taxi.arff` i `nyc_taxi_reg.arff` (`build_regression_arff.py` używa `neighbor_avg_demand`).
- **Stream:** przeliczenie wszystkiego, co używa NYCTaxi:
  - **E1:** 8 wariantów × 5 seedów;
  - **E3:** 10 wariantów × 5 seedów;
  - **E6:** 5 wariantów × 5 seedów.

  E2, E4 i E5 nie używają NYCTaxi.

  Testy Friedmana, Nemenyiego i Wilcoxona liczone są dla całego bloku, więc E1 i E3 trzeba przeliczyć **w całości** albo przeliczyć NYCTaxi osobno i ponownie policzyć testy dla bloku. Przebiegi są deterministyczne: liczyć do katalogu tymczasowego, porównać i dopiero potem podmienić.
- **Analysis:** regeneracja tabel i wykresów E1, E3, E6 i cross. Dotknięte: Tab. 4.1–4.5, 4.11–4.16, 4.33, 4.34, tabele w Dodatku C.1, C.3, C.6, Rys. 4.16 (`e3_kappa_timeseries_NYCTaxi`), Rys. 4.18 (`e3_importance_evolution_NYCTaxi`), 4.31–4.33.
- **Tekst:** zaktualizować liczby dla NYCTaxi w rozdziale 4 i wnioski, jeśli się zmienią. Tab. 3.6 i Dodatek A.2 (Tab. 1.1): opis cechy.
- **Weryfikacja:** zbiory poza NYCTaxi muszą wyjść identyczne (diff CSV bez kolumn czasowych i pamięciowych).

---

## D2. NYC Taxi: złe nazwy stref w komentarzach 🔴

`preprocessing/config.py`, komentarze przy `NYC_ZONES`. Same numery stref (dane) są prawidłowe.

| ID | W komentarzu | Faktycznie (TLC) |
|---|---|---|
| 37 | Central Harlem | Bushwick South (Brooklyn) |
| 42 | Central Park | Central Harlem North (Manhattan) |
| 62 | Crown Heights North | Crown Heights South (Brooklyn) |
| 114 | Inwood Hill Park | Greenwich Village South (Manhattan) |
| 119 | Kips Bay | Highbridge (Bronx) |
| 168 | Meatpacking/West Village West | Mott Haven/Port Morris (Bronx) |
| 169 | Midwood | Mount Hope (Bronx) |

**Najpewniej zamierzone ID** (według nazw z komentarzy): 41 Central Harlem, 43 Central Park, 61 Crown Heights North,
128 Inwood Hill Park, 137 Kips Bay, 158 Meatpacking/West Village West, 165 Midwood.
Popyt w czerwcu 2023 (kursy na godzinę):

| Zamierzona | Kursy/h | Użyta | Kursy/h |
|---|---|---|---|
| 43 Central Park | 75 | 42 | 4.2 |
| 137 Kips Bay | 49 | 119 | 0.3 |
| 158 Meatpacking | 41 | 168 | 0.6 |
| 41 Central Harlem | 11 | 37 | 0.8 |
| 61 Crown Heights N. | 1.1 | 62 | 0.3 |
| 128 Inwood Hill Park | 0.0 | 114 | (wysoki) |
| 165 Midwood | (b. niski) | 169 | 0.2 |

**Poprawka (do decyzji):**
- (a) poprawić tylko komentarze i zostawić obecne ID;
- (b) przejść na zamierzone ID. Zmienia to zbiór stref, więc trzeba przeliczyć to samo co w D1.

Zamierzone strefy też bywają puste (128, 165), więc przy (b) warto wybrać 20 stref według progu popytu
(np. ≥ 5 kursów/h w każdej kategorii), a nie według nazw. Wiąże się z D4 i D10.

---

## D3. NYC Taxi: `neighbor_avg_demand` z tej samej godziny `t` 🟡

**Opis.** Wszystkie cechy historyczne używają `shift(1)` (komentarz w kodzie: *„so the current hour never leaks in”*), ale
`neighbor_avg_demand` bierze `trip_count` sąsiadów z **tej samej** godziny `t` (`_add_zone_features`, pivot bez przesunięcia).

**Praca to opisuje:** `main.tex:2849–2850` mówi *„a per-timestamp cross-zone average at the same t, not a temporal lag”*.
Kod jest więc zgodny z tekstem, ale metodologicznie jest to informacja niedostępna w chwili predykcji.

**Kontekst:** praca definiuje zadanie NYC jako *nowcasting* („the label describes the hour that has just been observed”,
§3.4.2, s. 68). Przy takim ujęciu cechy z bieżącej godziny są dopuszczalne; podobnie bieżące są cztery cechy `avg_*` (Tab. 3.6).
Dla klasyfikacji D3 jest więc spójne z tekstem.

**Ryzyko:**
- **E6 (regresja `trip_count`):** popyt sąsiadów w chwili `t` silnie przewiduje własny popyt w chwili `t`, więc R² dla NYCTaxi może być zawyżone.
- **Klasyfikacja:** wpływ mniejszy, ale ten sam mechanizm.

**Do decyzji przy D1:**
- (a) zostawić „same t” jak opisano w pracy;
- (b) zmienić na `shift(1)` (popyt sąsiadów z poprzedniej godziny), co jest spójne z pozostałymi cechami. Wymaga zmiany `main.tex:2849–2851`.

Rekomendacja: (b). Przy D1 i tak przeliczamy wszystko z NYCTaxi, więc ta zmiana nic nie kosztuje dodatkowo.

---

## D4. NYC Taxi: kategorie `ZONE_TYPE` 🟡

Liczności 7/2/5/6 zgadzają się z `main.tex:2602`, ale podział jest umowny:
- Greenwich Village South (Manhattan, Yellow Zone) jest w grupie „residential”;
- Central Harlem North, Washington Heights South oraz strefy z Bronksu i Brooklynu są w grupie „suburban”.

**Do decyzji przy D1:** zostawić podział i opisać w pracy kryterium albo oprzeć go na kategorii TLC
(`service_zone`: Yellow Zone / Boro Zone / Airports). Zmiana kategorii zmienia cechę `zone_type`, więc trzeba przeliczyć to samo co w D1.

---

## D10. NYC Taxi: brakujące godziny 🔴 (krytyczne)

**Opis.** `aggregate.py` grupuje kursy po `(strefa, godzina)`, więc godzina bez żadnego kursu **nie ma wiersza**.
`features.py` liczy potem wszystko po **wierszach**, a nie po godzinach:
- `trip_count_lag1` / `lag2` (`shift(1)`, `shift(2)`) dla rzadkich stref wskazują na „poprzedni wiersz”, czyli często kilka godzin albo dni wcześniej;
- `rolling_mean_4h/12h/24h` i `rolling_std_24h` to ostatnie 4, 12 i 24 **wiersze**;
- target `demand_level` porównuje z rosnącą medianą tylko godzin z co najmniej jednym kursem, a godziny zerowe są pominięte;
- warm-up „24 h” (`_WARMUP_ROWS = 24`) to 24 wiersze.

**Dowód** (`nyc_taxi_aggregated.csv`, 2022–2024 = 26 304 godziny):

| Strefa | Brakujących godzin | Mediana kursów w istniejących |
|---|---|---|
| 169 Mount Hope | 82.7% | 1 |
| 119 Highbridge | 80.6% | 1 |
| 62 Crown Heights S. | 70.4% | 1 |
| 168 Mott Haven | 58.8% | 1 |
| 37 Bushwick South | 57.6% | 1 |
| 244, 7, 42 | 11–20% | 2–4 |
| 138 LaGuardia | 9.7% | 163 |
| pozostałe 11 | ≤ 1.3% | 26–214 |

Dla 5 stref cechy „4h/12h/24h” i lagi nie mają więc znaczenia czasowego, a etykiety przy medianie 1 kursu są w dużej mierze szumem
(`trip_count > 1` czy nie).

**Rozbieżność z pracą:**
- §3.4.2 i Tab. 3.6 opisują „rolling mean (4 h, 12 h, 24 h)”, `trip_count_{t−1}` i „24-hour warm-up per zone”;
- target opisany jest jako mediana „all previous hourly trip counts”.

**Poprawka:**
- uzupełnić siatkę godzin: dla każdej strefy `reindex` na pełny zakres godzin, z `trip_count = 0`;
- cechy `avg_*` dla godzin zerowych: NaN, a MOA zapisze je jako `?`;
- dopiero potem liczyć lagi, okna i target;
- rozważyć też wymianę stref o bardzo niskim popycie (zob. D2).

Zmienia to liczbę instancji (dziś 405 306), więc trzeba poprawić §3.4.2 i Tab. 3.4.

**Co wymaga:** to samo przeliczenie co D1 (NYCTaxi w E1, E3 i E6). Zrobić w jednym kroku z D1–D4.

---

## D11. NYC Taxi: drobne 🟡
- **Filtry kursów są w porządku.** Sprawdzone na plikach 2022-03 i 2024-07:
  - usuwają 2–4% kursów, głównie ujemne opłaty (zwroty i anulacje), zerowy dystans i czas poniżej minuty;
  - około 11% usuniętych to prawdziwe kursy z brakującym dystansem;
  - najwięcej traci strefa 168 (66–80% zostaje), bo ma bardzo mało kursów.
  - Liczenie `trip_count` przed filtrami: zob. **D12**.
- **Przypisanie do godziny jest poprawne:** `dt.floor("h")`, więc kurs z 10:59 trafia do godziny 10:00. Liczy się według czasu odbioru, a znaczniki TLC są w czasie lokalnym NY.
- **DST:** jesienią godzina 01:00 występuje dwa razy i jest sklejana w jeden wiersz, a wiosną godziny 02:00 brakuje. To dwie godziny rocznie, pomijalne.
- `_prepare_frame` ustawia `utc=True` na czasie lokalnym. Godzina się nie przesuwa, ale etykieta strefy czasowej jest błędna. Kosmetyka.
- `hour_since_midnight = hour + minute/60`, ale minuta to zawsze 0, więc to ta sama wartość co godzina i dubluje `sin_hour`/`cos_hour`.
- `avg_tip_pct`: napiwki gotówkowe nie są rejestrowane (`tip_amount = 0`), a gotówką płaci 16–20% kursów, więc cecha jest zaniżona i zależy od udziału gotówki.

---

## D12. NYC Taxi: `trip_count` liczony po filtrach 🔴

**Opis.** `aggregate.py` najpierw odrzuca rekordy z dystansem spoza 0.1–100 mil, opłatą spoza 1–500 $ i czasem spoza 1–180 min,
a dopiero potem liczy `trip_count`. Te filtry dotyczą jakości rekordu, a `trip_count` opisuje popyt (liczbę odbiorów).

**Dowód** (2022-03, 2024-07): filtry usuwają 2–4% kursów w 20 strefach. Około 11% usuniętych to prawdziwe kursy
(opłata > 0, czas ≥ 1 min) z niezapisanym dystansem (`trip_distance = 0`).

**Poprawka:**
- `trip_count` liczyć z wszystkich odbiorów w strefie i godzinie: bez filtrów dystansu i opłaty; ewentualnie odrzucić tylko oczywiste duplikaty lub anulacje (ujemna opłata);
- filtry stosować wyłącznie przy liczeniu średnich `avg_trip_distance`, `avg_trip_duration`, `avg_fare_amount` i `avg_tip_pct`.

**Co wymaga:** zmiana tylko w `aggregate.py`; przeliczenie to samo co D1 i D10 (NYCTaxi w E1, E3 i E6). Zrobić razem z D10.

---

## D5. NHTS: `trip_purpose` dla edycji 2009 🟡

**Opis.** Edycja 2009 to 1 041 075 z około 1,99 mln wierszy strumienia NHTS (około 52%).
- `WHYTO` w 2009 ma grupowane kody (1, 10–14, 20–24, 30, 40–43, 50–55, 60–65, 70–73, 80–83, 97), a `_WHYTO_BUCKET` jest zrobiony pod kody z 2017 (1–19, 97).
- **55% wierszy z 2009** nie ma dopasowania. Zapasowe źródło `trippurp` zawiera tekst (`NHB`, `HBSHOP`, `HBO`, `HBSOCREC`, `HBW`), więc też nie działa i te wiersze dostają medianę.
- **Pozostałe około 45%** (kody 1, 10–14, 97) trafia do słownika przypadkiem, ale znaczy co innego. Na przykład 10–14 to w 2009 cele związane z pracą. Trzeba to potwierdzić w codebooku NHTS 2009.
- Edycje 2017 i 2022 są poprawne (0% braków).

**Skutek:** cecha nic nie znaczy w ponad połowie strumienia, a na granicy 2009→2017 pojawia się sztuczna zmiana rozkładu. To dryf wynikający z przetwarzania, a nie z danych.

**Opcje:**
- (a) mapowanie kodów 2009 (`WHYTO` z codebooka) na te same grupy 1–9;
- (b) tylko tekst: opisać w §3.4.3 i §3.16.1.

**Co wymaga (a):** nowe `nhts_features.csv` i `nhts.arff`, przeliczenie NHTS w **E1 i E3**, regeneracja tabel E1, E3 i cross oraz Rys. 4.2 (`e1_kappa_timeseries_NHTS`) i Rys. 4.18 (`e3_importance_evolution_NHTS`).
Warto zrobić razem z D1, w jednym przeliczeniu E1 i E3.

---

## D6. NHTS: target `mode_target` źle zakodowany 🔴 (krytyczne)

**Opis.** `config.py` mapuje `TRPTRANS` na klasy jednym zestawem kodów dla wszystkich edycji:
1–7 → `PRIVATE_VEHICLE`, 10–16 → `PUBLIC_TRANSIT`, 17–19 → `ACTIVE`. Pozostałe kody (8, 9, 20+, 97) są odrzucane.
Każda edycja NHTS numeruje jednak środki transportu inaczej.

**Dowód z danych** (`nhts_joined.csv`; mediana prędkości i dystansu dla kodu, policzona tylko na wierszach z dodatnim dystansem i czasem):

| Edycja | Kod | Mediana mph / mil | Najpewniej | Klasa w kodzie |
|---|---|---|---|---|
| 2017 | 1 | 2.2 / 0.4 | pieszo | PRIVATE_VEHICLE ❌ |
| 2017 | 2 | 5.7 / 1.2 | rower | PRIVATE_VEHICLE ❌ |
| 2017 | 17–18 | 12–22 / 4–7 | taxi, wynajęte auto | ACTIVE ❌ |
| 2017 | 19 | 301 / 775 | samolot | ACTIVE ❌ |
| 2022 | 14 | 321 / 1012 | samolot | PUBLIC_TRANSIT ❌ |
| 2022 | 17 | 22.9 / 7.0 | (do sprawdzenia w codebooku) | ACTIVE ❓ |
| 2022 | 20 (pieszo?) | — | — | odrzucony ❌ |
| 2009 | 17–19 | 8–12 / 3–5 | metro, tramwaj, prom | ACTIVE ❌ |
| 2009 | 23–24 (rower, pieszo?) | — | — | odrzucone ❌ |

W 2009 klasy 1–7 → `PRIVATE_VEHICLE` wyglądają poprawnie (około 22–30 mph).

**Skutek:**
- Klasa `ACTIVE` w 2009 i 2017 zawiera głównie transport zmotoryzowany, a prawdziwy ruch pieszy i rowerowy z 2009 i 2022 jest odrzucany.
- W 2017 pieszo i rowerem trafia do `PRIVATE_VEHICLE`.
- Granice edycji wprowadzają więc sztuczny, ogromny dryf etykiet, który nie ma nic wspólnego z rzeczywistością.
- Wyniki NHTS w E1 i E3 oraz opis klas w §3.4.3 i Tab. 3.7 są przez to niewiarygodne.

**Poprawka:** osobne mapowanie `TRPTRANS` → klasa dla każdej edycji, według codebooków NHTS 2009, 2017 i 2022
(`config.py`: słownik `{edycja: {kod: klasa}}`; `nhts/features.py`: `_add_target` mapuje po `edition_year`).
Kody trzeba potwierdzić w codebookach. Powyższa tabela to wnioski z prędkości, a nie z dokumentacji.

**Co wymaga:**
- nowe `nhts_features.csv` i `nhts.arff`;
- przeliczenie NHTS w E1 i E3 (razem z D1 i D5, jednym przebiegiem);
- regeneracja tabel E1, E3 i cross oraz Rys. 4.2 (`e1_kappa_timeseries_NHTS`) i 4.18 (`e3_importance_evolution_NHTS`);
- poprawa opisu klas i liczności w §3.4.3, Tab. 3.4 i Tab. 3.7.

Zmieni się też liczba wierszy NHTS, bo ruch pieszy i rowerowy z 2009 i 2022 przestanie być odrzucany.

---

## D7. Przeciek etykiet między wierszami z tej samej chwili czasu 🟡

**Opis.** Strumień Yahoo to 80 tickerów posortowanych po `(Date, Ticker)`: dla każdej daty `t` po kolei 80 wierszy.
Target wiersza `(t, ticker)` to zwrot `t → t+1`. W protokole prequential etykieta jest ujawniana od razu po predykcji,
więc zanim model oceni ticker B w dniu `t`, poznał już etykiety tickerów A… z **tego samego dnia `t`**, czyli kierunek rynku
w dniu `t+1`. Ruchy spółek są silnie skorelowane (czynnik rynkowy), więc kolejne wiersze z tej samej daty zdradzają target.
W rzeczywistości żadna z tych etykiet nie jest znana przed zamknięciem sesji `t+1`.

**Dowód** (`results/master_summary.csv`, E1, YahooFinance; 3 klasy, rozkład 36/32/32%):
- `NoChange` (powtarza etykietę poprzedniego wiersza): accuracy **0.507**, kappa **0.248**. Dla prawdziwej predykcji zwrotu na następny dzień oczekiwane jest około 0.33 / 0.0.
- W danych średnio **56,6%** tickerów w danym dniu ma tę samą etykietę.
- ARF ma kappa 0.28, czyli tylko nieco więcej niż `NoChange`. Duża część „wyniku” na Yahoo pochodzi z tego przecieku.

**Rozbieżność z pracą:** §4.1.3 (*Temporal Kappa and Autocorrelation Effects*, s. 117) tłumaczy siłę `NoChange` na Yahoo
„autokorelacją” i „short-term label persistence”. Faktyczny mechanizm to współbieżne etykiety innych tickerów z tej samej daty.

**NYC Taxi: ten sam mechanizm, słabszy.** Wiersze to 20 stref w tej samej godzinie `t`. Etykieta (popyt w godzinie `t`
wysoki lub niski) jest silnie skorelowana między strefami (popyt w całym mieście). `NoChange` ma kappa 0.274. D3 to jawna wersja
tego samego zjawiska. Przy ujęciu *nowcasting* (§3.4.2) etykiety innych stref z tej samej godziny są znane na koniec
tej godziny, więc dla NYC jest to bardziej kwestia opisu niż błąd.

**Opcje poprawki (do decyzji):**
- (a) **Target rynkowo neutralny (Yahoo):** etykieta z nadwyżkowego zwrotu `r_i(t+1) − średnia_wszystkich(t+1)` zamiast surowego zwrotu. Usuwa czynnik wspólny, a `NoChange` powinien spaść do poziomu losowego. Zmiana tylko w preprocessingu.
- (b) **Opóźnione etykiety w runnerze:** etykiety wierszy z chwili `t` ujawniane dopiero po przetworzeniu wszystkich wierszy z `t` (dla Yahoo dopiero od `t+1`). Rozwiązuje problem dla Yahoo i NYC jednocześnie, ale wymaga zmiany pętli prequential i semantyki ewaluacji. Duża zmiana.
- (c) **Tylko tekst:** opisać mechanizm poprawnie w §4.1.3 i §3.16 jako ograniczenie reprezentacji strumienia (§3.4.5) i zinterpretować wyniki Yahoo/NYC jako górną granicę.

**Co wymaga (a):** nowe `yahoo_features.csv`, `yahoo_finance.arff` i `yahoo_finance_reg.arff` (target regresji też jest zwrotem `t+1`),
przeliczenie YahooFinance w **E1, E3 i E6** (te same bloki co D1, więc jedno wspólne przeliczenie), regeneracja tabel i rysunków
(Rys. 4.2 `e1_kappa_timeseries_YahooFinance`, Rys. 4.16 `e3_kappa_timeseries_YahooFinance`) oraz zmiana opisu targetu w §3.4.1 i Tab. 3.5.

---

## D8. Yahoo: dywidendy w `Close` 🟡

`download.py` pobiera dane z `auto_adjust=False`, a `features.py` liczy wszystko z `Close`, a nie z `Adj Close`. Podziały akcji są uwzględnione
(nie ma skoków stosunku `Adj Close`/`Close` > 5%), ale dywidendy nie. W **1 748 z 201 059** wierszy (około 0,9%) korekta dywidendowa przekracza 0,5%,
czyli próg klasy. Spadek kursu w dniu ex-dividend może więc dać sztuczną etykietę `DOWN`, a cechy zwrotów są lekko zaburzone.
**Poprawka:** liczyć zwroty i target z `Adj Close` (albo `auto_adjust=True`). Zmienia ARFF Yahoo, więc warto zrobić razem z D7.

## D9. Yahoo: skale cech między tickerami i OBV 🟡

**Opis.** 80 tickerów jest wymieszanych w jednym strumieniu, a 13 z 36 cech jest w jednostkach absolutnych: `Open`, `High`, `Low`, `Close`,
`Volume`, `SMA_5`, `SMA_20`, `EMA_12`, `EMA_26`, `MACD`, `ATR_14`, `Momentum_10` i `OBV`. Tab. 3.5 (s. 67) wymienia je zgodnie z kodem, więc kod
jest zgodny z tekstem. Jest to jednak słabość projektowa.

**Dowód** (`yahoo_features.csv`, mediana dla każdego tickera; podane min i max po tickerach):
- `Close` / `SMA_20`: od 6.6 do 532;
- `Volume`: od 4.7e5 do 4.2e8;
- `ATR_14`: od 0.29 do 11.8;
- `OBV`: od −6.6e8 do 5.7e10.

Dla porównania cechy względne mają podobny zakres u wszystkich tickerów, np. `Volume_zscore` −0.31…−0.19, a `daily_return` około 0.

**Skutki:**
- Drzewa mogą dzielić po poziomie ceny, czyli w praktyce rozpoznawać ticker, a nie uczyć się ogólnej reguły.
- `OBV` to skumulowana suma od początku danych (dla AAPL średnia w ostatnim roku jest około 6,5 razy większa niż w pierwszym), więc z konstrukcji ma trend. Daje to sztuczny dryf cechy i zależy od daty startu.
- Detektor KS na Level 2 będzie zgłaszał te cechy jako dryfujące z powodu trendu cen, a nie zmiany zależności od targetu. Wpływa to na S2, S4 i DA-*.
- Drobiazg: korelacja `daily_return` i `log_return` wynosi 0.9986, więc są praktycznie identyczne.

**Opcja poprawki:** cechy względne, tzn. `SMA_k/Close − 1`, `EMA_k/Close − 1`, `MACD/Close`, `ATR_14/Close`, `Momentum_10/Close`;
zamiast `OBV` jego zmiana albo z-score w oknie; surowe OHLCV usunąć albo zastąpić np. `(High − Low)/Close` i `Open/Close(t−1) − 1`.
Zmienia to definicje cech w Tab. 3.5 i Dodatku A.1 (s. 179) oraz liczbę cech.

**Co wymaga:** to samo przeliczenie co D7 (Yahoo w E1, E3 i E6), więc jeśli w ogóle, to razem z D7.
Bez poprawki wystarczy opisać to w §3.16.

---

## T3. Yahoo: survivorship bias 🔴
80 tickerów to spółki duże **dzisiaj**, z danymi wstecz od 2015. Spółki, które w tym czasie upadły albo wypadły z indeksu, są pominięte.
Poprawka: dopisać jedno zdanie w §3.16.1 (*Dataset-Related Limitations*, s. 110). Dane się nie zmieniają.

---

## C1. `preprocessing/common/arff.py`: przypadki brzegowe 🔴

Dla obecnych danych plik działa poprawnie (ARFF-y są identyczne bajt w bajt z oryginałami). Poniższe przypadki dziś nie występują,
ale przy zmianach danych (np. przy poprawce D6) mogą po cichu wygenerować błędny plik.

1. **Nominal: nagłówek ≠ dane** (`_format_value`, gałąź `nominal`).
   - Nagłówek zapisuje `str(v)` (np. `{1.0,2.0}`), a dane `str(int(val))` (np. `1`), więc MOA odrzuci plik.
   - `int(val)` obcina też liczby niecałkowite (2.5 → `2`), choć komentarz mówi tylko o „integral floats”.
   - Poprawka: jedna funkcja formatująca wartość nominalną, używana i w nagłówku, i w danych.
2. **Braki danych.** Rozpoznawane są tylko `None` i `float` NaN.
   - `pd.NA` (kolumny `Int8`/`Int16`, np. `age_group`) wywoła błąd formatowania.
   - `np.float32` NaN zostanie zapisany jako `nan` zamiast `?`.
   - Poprawka: `pd.isna(val)`.
3. **Brak cytowania wartości nominalnych.** Nazwy atrybutów są cytowane (`_quote_if_needed`), wartości w `{...}` i w danych nie. Wartość ze spacją albo przecinkiem zepsuje plik.
   - Poprawka: cytować wartości tą samą regułą.
4. **Drobiazgi:**
   - `write_numeric_arff` otwiera plik bez `encoding="utf-8"`, tworzy katalog przez `os.path.dirname(path)` bez `abspath` i nie cytuje nazw atrybutów;
   - `hasattr(series, "cat")` zamienić na `isinstance(series.dtype, pd.CategoricalDtype)`.

**Co wymaga:** tylko zmiana kodu. Weryfikacja: wszystkie obecne ARFF-y muszą mieć identyczne sha256 jak przed zmianą. Niczego nie trzeba przeliczać.
Najlepiej zrobić to **przed** regeneracją danych dla D1, D5 i D6.

---

## T1. NHTS: `vehpub` 🔴
`main.tex:2659` mówi, że tabela pojazdów jest dołączana. `nhts/load.py` wczytuje tylko trip, person i household.
**Poprawka:** usunąć tę wzmiankę z tekstu. Wyniki się nie zmieniają.

## T2. Stream: opis detekcji Level 2 🔴
`main.tex:3339` mówi, że `PerFeatureKSWIN` używa `KSWINSingleFeature` dla każdej cechy. W kodzie `TwoLevelDriftDetector`
wywołuje `PerFeatureKSWIN.testWindows` (test KS między oknem referencyjnym a oknem po alarmie) i z `KSWINSingleFeature` nie korzysta.
**Poprawka:** dopasować zdanie do kodu. Wyniki się nie zmieniają.

---

## A1. Rys. 4.6 poza pipeline 🟡
`e1_feature_importance_warmup.pdf` tworzy skrypt `generate_e1_warmup_figure.py` w folderze pracy, z ręcznie wyeksportowanego CSV.
**Opcja:** przenieść go do `analysis/experiments/e1.py`.

## A2. `e5_alarm_effectiveness.pdf` niedeterministyczny 🟡
Losowy jitter punktów zmienia plik przy każdym uruchomieniu. **Opcja:** ustawić stały seed (`np.random.default_rng(0)`).

## A3. Nieużywane artefakty 🟡
Lista jest w raporcie z refaktoru analysis (m.in. `e3_timelines/*`, `cross_rq_summary`, `tab_e1/e2_avg_ranks_kappa`,
tabele Nemenyiego i Wilcoxona dla `kappa_temporal` i `recovery_time`). **Opcja:** usunąć albo wyłączyć w `config.PER_DATASET_FIGURES`.

---

## Kolejność prac (propozycja)
1. Zdecydować D3, D4, D5, D7, D8 i D9.
2. C1: utwardzić `common/arff.py` (hashe obecnych ARFF bez zmian).
3. Preprocessing: D1, D2, D6, D10, D12 (oraz D3, D4, D5, D7, D8 i D9, jeśli tak zdecydujemy), potem regeneracja ARFF. Zbiory poza NYC i NHTS muszą mieć identyczne hashe.
4. Stream: przeliczenie E1, E3 i E6 do katalogu tymczasowego, porównanie i podmiana `results/`.
5. Analysis: regeneracja tabel i wykresów, diff z wersją w pracy.
6. Tekst: T1, T2, T3, opis cech NYC (i NHTS) oraz liczby w rozdziale 4.
