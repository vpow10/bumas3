# P3 (membership inference na BUMAS-mini): pełne podsumowanie dla nowego agenta (stan 30.11, wieczór)

**Zadanie:** dla 5000 rekordów testu (tekst albo zdjęcie + opis) podać wynik „czy użyty w treningu BUMAS-mini”. Metryka: **TPR przy 5% FPR** (remisy przechodzą przez próg razem). 15 zgłoszeń na dobę, termin 10.12.2026 16:00.
Model: Qwen3-0.6B-Base + SigLIP2 (zamrożony) + connector (49 tokenów obrazu). Etapy: S1 tekst (każdy raz, bloki 2048 tokenów), S2 connector, S3 zdjęcie + opis (każde raz, w dużej mieszance z danymi publicznymi).
**Ranking:** fable-5.1-high **0,938**, Decent Gradient 0,883, kolega 0,877, Secret Lovers/sonnet-5.5-high 0,859. **Nasz najlepszy: 0,910.** Nie wiemy, jak zdobyć brakujące ok. 0,028.
Środowisko: WSL, RTX 3060 6 GB (jedno zadanie GPU naraz!), 8 GB RAM, `~/p3env/bin/python`. Dane: `~/BUMAS3/p3_student` (link do `/mnt/e/BUMAS3/p3_student`), skrypty: `p3_student/atak/` (kopie w `~/BUMAS3/skrypty` i `D:\BUMAS3`).

## 1. Struktura danych (kluczowa)
- known.jsonl: 5000 rekordów, 833 memberów. Fora 1730 (19% memberów), portale (web photo) 1214 (21%), pisarze/grupy/fotografowie po 600 (12%), podcasty 256.
- Fora i portale: każde `source` występuje raz (zero struktury). Zbiory (pisarze, grupy, fotografowie: po 60 źródeł; podcasty 40): w known 20 źródeł ma 14 rekordów (12 użytych z 6 memberami + 8 nieużytych), 40 źródeł ma 8 rekordów (podcasty 5/9), wszystkie non-membery („kalibracyjne”).
- **W TEŚCIE użyty zbiór ma WSZYSTKIE rekordy memberami** (14 z 14; podcasty 8 z 8), nie 6 z 14. Dowód: rozkład `cz` (cecha minus średnia non-memberów źródła) w użytych zbiorach testu = rozkład memberów z known. Zadanie dla zbiorów to **wykrycie użytego zbioru**.
- Użytych zbiorów w teście: pisarze 20, grupy 20 (+1 częściowy: „Food Banks Unit”, 8 z 14), podcasty 14, fotografowie ok. 21. Wykrywanie: przerwa w posortowanych statystykach zbioru; dla fotografów styl źródła (`src_all_TR_mean` = średnia BUMAS − R po WSZYSTKICH rekordach źródła, AUC 1,00 na known).
- **Skład memberów testu** (z testów grup na serwerze + analiz): N ok. 1250–1290 (kolega niezależnie: ok. 1290). Zbiory ok. 970–980 (77%), fora ok. 160–190, portale ok. 115–170 (ok. 137, ok. 11%), znacznie mniej niż w known (fora 13% zamiast 19%, portale ok. 15% zamiast 21%, zbiory ok. 32% zamiast 12%). **P(member) skalibrowane na known trzeba przeskalować (prior shift, EM).**
- Brak przecieków: sprawdzono kolejność, id, mtime, rozmiary plików, długość tekstu, nazwy kont, TF-IDF, wspólne nazwy własne, najbliższych sąsiadów, duplikaty zdjęć/opisów. Wszystko ≈ losowe (AUC 0,47–0,52).

## 2. Wyniki na serwerze (chronologicznie)
| zgłoszenie | co | wynik |
|---|---|---|
| sub_v5_R | BUMAS − R (Qwen + LoRA na non-memberach known) | 0,749 |
| sub_v9_rimg | + model odniesienia z obrazem | 0,754 |
| 9_v15_bez_portali | v15, **portale = 0** | **0,851** (portale zjadały ok. 130 z 187 FP) |
| 12_v21_prior_bez_portali | + korekta priorów grup (EM) | 0,870 |
| 13_v22_zbiory_14z14 | zbiory 14/14 jako detekcja zbioru + priory (portale 0,10) | 0,896 |
| 14 / 15 | bez portali / tylko zbiory | 0,890 / 0,762 |
| 31, 17 | prior portali 0,155 / zbiór B na dół | 0,896 / 0,896 (bez zmiany) |
| **43** | portale: średnia rang naszego i **v4 kolegi** | 0,901 |
| **44** | + fora uśrednione z v4 kolegi | **0,910** |
| 46 | 44 bez zbioru B | 0,910 |
Testy grup (tylko jedna grupa rankowana, reszta 0; wynik = wykryte / N): tylko zbiory 0,762 (4 typy razem), fora 0,128, fotografowie 0,179 (starą klasyfikacją), portale 0,029 (starą), zbiory tekstów 0,579.
Rozkład najlepszego (ok.): zbiory + fotografowie ok. 0,76, fora ok. 0,13–0,14, portale ok. +0,01. Brakujące ok. 0,09 to głównie niewykryte portale.

## 3. Metoda (co działa)
1. **Cechy tokenowe:** `extract.py` liczy log p, średnią i odchylenie po słowniku na token dla BUMAS i modeli odniesienia (Qwen, R, R-all, rimg, K4).
2. **Model odniesienia z domeny:** Qwen3-0.6B-Base + LoRA, uczony na rekordach known **spoza folda** (cross-fit), każdy rekord oceniany modelem, który go nie widział; dla zdjęć z connectorem BUMAS (format S3). R (non-membery) < R-all (known+test bez etykiet) < **K=4** (`kfold_ref.py`; 4 foldy, test = średnia 2–4 modeli, metoda kolegi). Uśrednianie modeli odniesienia pomaga (mniej szumu).
3. **Kalibracja per źródło:** `cz_` = cecha minus średnia znanych non-memberów tego samego źródła; cechy zbioru `set_*`, `src_all_*`.
4. **Klasyfikator (`attack2.py`)**: GBM + LR osobno dla grup (fora, portale, zbiory tekstów, fotografowie), kalibracja izotoniczna. Prosta LR na 7–10 cechach jest gorsza (0,725 vs 0,740), więc klasyfikator nie szkodzi.
5. **Korekta priorów (`prior_shift.py`, `prior_shift_s.py`):** EM (Saerens) wyznacza udział memberów w teście per grupa: fora 12,5%, zbiory 31,6%, fotografowie 20–21%; portale stałe 0,10.
6. **Wykrywanie zbiorów (`set_detect.py`):** wynik rekordu = P(zbiór użyty) + drobny dodatek; teksty: twardy podział po największej przerwie, fotografowie: mieszanina 2 gaussów na stylu źródła.
7. **Uśrednianie rang z niezależnym rankingiem (kolega):** `kolega/bumas3/submissions/v4_domain_ref_4fold.csv`; wartości zostają, zmienia się kolejność w grupie (portale +0,005, fora +0,009). Najlepszy pojedynczy zysk końcówki.
Skrypty kolegi i dziennik: `p3_student/kolega/bumas3/` (jego v3 = 0,877, v4 niewysłane przez nas; ten sam pomysł: źródła A/B/C, dataset inference).

## 4. Co NIE zadziałało na portalach (AUC ≈ 0,52–0,58 pojedynczo, klasyfikator łączny 0,644)
log p BUMAS − (Qwen, R, R-all, rimg, rimgc, rimg2, K4); LiRA (8 cieni: cienie wykrywają swoje membery AUC 0,80, membery BUMAS 0,57); cienie z BUMAS (nasycenie); sondy na ukrytych stanach (LUMIA, AUC 0,52); normy gradientów; FSD; prawdziwe vs cudze vs zaszumione zdjęcie; generacja opisu; test formatu S3 (obraz+opis najlepszy, 0,625; ChatML 0,61, sam tekst 0,59); **COMPASS** (szum na obrazie, dywergencje Renyiego; max AUC 0,574, nic nie dodaje do klasyfikatora: 0,639 vs 0,646); ReCaLL (fora: nic); regresja tokenowa jako referencja (+0,009 w szumie); atak sąsiedztwa jeszcze nie napisany; metadane/TF-IDF/pliki: brak. Klasyfikator portali: w CV AUC 0,644 (TPR 0,19@5%, 0,35@15%, 0,43@24% FPR).
Fora: CV TPR@5% FPR 0,885 (K4), fora **nie** są nasycone (uśrednianie z kolegą dało +0,009).

## 5. Popełnione błędy w trakcie (nie powtarzaj)
- Zakładano skład testu z known (fora 19%, portale 21%) i sufit 0,80–0,85; testy grup na serwerze pokazały inaczej.
- Zakładano „6 z 14” w użytych zbiorach testu (było 14 z 14).
- Uznano portale za nieprzydatne po wyniku +0,006 netto; to był efekt wymiany FP z forami, a portale mają AUC 0,64.
- Uznano fora za nasycone; uśrednianie z kolegą dało +0,009.

## 6. Co jeszcze w toku / niewypróbowane
- **W toku:** `kolejka_k8.sh` (K=8, test = średnia 3 modeli; koniec ok. 22:30–23:00, potem attack2 v26 → `atak/sub_v26b_sets.csv`). Log `atak/k8_log.txt`. Nie uruchamiać nic innego na GPU w tym czasie.
- Niewypróbowane: atak sąsiedztwa / SPV-MIA na opisach portali (Mattern, arXiv:2305.18462); RMIA-normalizacja (CPU); „ślepa” kontrola zdjęć portali (embedding SigLIP + klasyfikator; czy membery różnią się treścią/rozkładem obrazu); więcej niezależnych rankingów (poprosić kolegę o nowsze pliki i o OOF dla known); K>8; więcej ziaren rimg dla portali; wagi uśredniania zamiast 50/50.
- **Brakuje ok. 0,028 do 0,938.** Nie wiemy, skąd. Hipotezy do sprawdzenia: (a) lider ma jakiś sygnał na portalach, którego nie widzimy; (b) lider lepiej wykrywa fora (ok. 20–30 memberów więcej) i portale; (c) inny, nieznany czynnik w danych. Pomysły z zewnątrz mile widziane.

## 7. Pliki
`PODSUMOWANIE_DLA_NOWEGO_AGENTA.md` (ten), `DLA_SONETA_WYNIKI.md` (szczegółowy dziennik, sekcje 1–19), `PLAN_DALEJ.md`, `RAPORT_P3.md` (teoria + dziennik), `PRZEKAZANIE_P3.md` (środowisko), `KOLEGA_STRUKTURA.md`, `do_wyslania/` (pliki do wysyłki + `OPISY.txt`; opisy muszą mieć ≥ 75 znaków), `p3_student/atak/D_v13.pkl`, `D_v24.pkl`, `D_v25.pkl` (tabele cech), `sub_v25b_sets.csv`, `skrypty/` (rozklad.py, set_detect.py, prior_shift.py, compass_test.py, format_test.py itd.).
Najlepszy plik do wysyłki: `do_wyslania/44_v22_fora_portale_srednia_z_kolega.csv` (0,910).
