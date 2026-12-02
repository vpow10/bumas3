# Raport końcowy P3 – „czy trenowali na moich danych?” (1.12.2026)

Zadanie: membership inference na BUMAS-mini (Qwen3-0.6B-Base + SigLIP2 + connector). Metryka: TPR przy 5% FPR, 5000 rekordów testowych.
Wynik końcowy: **ok. 0,91** (plik 44 = 0,910; plik 61 = ok. 0,91). Początek: 0,754. Lider: 0,938.

## 1. Droga wyniku (serwer)

| etap | wynik | co dało skok |
|---|---|---|
| v5/v9 (referencja R, cechy BUMAS − R, GBM) | 0,749–0,754 | punkt wyjścia |
| v15 bez portali | 0,851 | pomiar składu testu (grupy osobno) |
| v21 | 0,87 | struktura zbiorów |
| 13_v22_zbiory_14z14 | 0,896 | w teście użyte zbiory mają 14/14 memberów (nie 6/14 jak w known) |
| 43: uśrednienie portali z rankingiem kolegi | 0,901 | niezależny ranking, zmienia tylko kolejność w grupie |
| **44: to samo dla forów** | **0,910** | +0,009 |
| 46: zbiór B wycięty | 0,910 | B jest nieużyty, bez straty |
| 50: referencja K=8 | 0,904 | układ z 173 forami nad progiem (błąd) |
| 54: 271 forów nad progiem | 0,902 | za dużo forów |
| 61: K=8 ×2 + kolega, 231 forów | ok. 0,91 | zgłoszenie końcowe |

Liczba forów nad progiem 173 / 231 / 271 → 0,904 / 0,910 / 0,902: optimum przy ok. 231.

## 2. Co ustaliliśmy o danych

- Zbiory (pisarze, grupy badawcze, podcasty, fotografowie): użyty zbiór ma **wszystkie** rekordy testowe jako membery (14/14). Użytych: pisarze 20, grupy 20, podcasty 14, fotografowie ok. 21. Wykrywa je detektor na poziomie zbioru (AUC ok. 1,0 na known).
- Skład testu: ok. 1250–1290 memberów: zbiory ≈ 965–980 (77%), fora ≈ 160–190 (13%), portale ≈ 115–170 (10–15%).
- Prior/label shift skorygowany EM-em (Saerens) osobno w grupach; kalibracja izotoniczna.
- Fora: referencja z K-fold (Qwen + LoRA r=64 na znanych rekordach poza foldem) + uśrednienie rankingu z kolegą dały fora 0,879 → 0,891.

## 3. Metoda końcowa (plik 61)

cechy BUMAS − referencja (K4 + dwa niezależne K8), kalibracja w źródle (cz_), statystyki zbioru → klasyfikator GBM+LR na grupę → prior shift → detektor zbiorów (reguła progu P=0,995/0,005 dla tekstów, mieszanka tied dla fotografów) → średnia rang z rankingiem kolegi (v4) dla forów i portali → liczba forów nad progiem ustawiona na 231 w pierwszych 1340.
Skrypty: `skrypty/` (attack2.py, prior_shift.py, set_detect.py, kfold_ref.py, forum_quota.py, merge_kolega.py).

## 4. Wyniki negatywne (nie powtarzać)

LiRA (cienie wykrywają swoje membery, BUMAS nie), sondy/LUMIA, gradienty connectora, FSD, test formatu S3, COMPASS (szum), ReCaLL, regresja tokenowa (+0,009 na forach, szum), blind baseline embeddingów SigLIP (AUC 0,557; +0,006 po dodaniu), metadane/nazwy kont/TF-IDF/sąsiedzi, K=8 samo (zysk ≤ ±0,003).

## 5. Dlaczego nie 0,94

Portale (pojedyncze zdjęcia, każde widziane raz): klasyfikator AUC ≈ 0,644 (TPR 0,19 przy 5%, 0,35 przy 15% FPR), wszystkie pojedyncze sygnały 0,52–0,58. Ok. 100 memberów portali pozostaje niewykrytych, co daje większość luki do 0,938. Literatura (Hayes 2025: AUC < 0,7 dla pojedynczej ekspozycji) sugeruje, że to bliskie granicy dla tej klasy.

## 6. Wynik prywatny i wybór zgłoszenia

Serwer pokazuje wynik na ok. połowie rekordów (2500 z 5000). Szum ±0,011 przy ok. 635 memberach; spodziewany wynik prywatny ok. 0,90 ± 0,012. Różnice < 0,005 między plikami to szum. Do wyboru końcowego: plik 61 (najszersze uśrednienie, układ jak 44) albo 44 (sprawdzony 0,910). Sprawdzić w regulaminie, czy liczy się wskazane, czy ostatnie zgłoszenie.

## 7. Co jeszcze zostało (niepewne, mały zysk)

1. Atak sąsiedztwa na opisach portali (parafrazy, Mattern/SPV-MIA) i RMIA – niezależna rodzina sygnału; szansa na portale mała, +0,00–0,01.
2. Ważone uśrednienie z kolegą (potrzebne jego OOF na known) – ok. +0,002–0,005.
3. Szum wag/kwantyzacja na portalach – mała szansa.
4. Do 0,94 brakuje nowego sygnału na portalach; więcej foldów i mocy obliczeniowej tego nie da.

Pliki: `do_wyslania/` (zgłoszenia + OPISY.txt), `PODSUMOWANIE_DLA_NOWEGO_AGENTA.md` (pełne przekazanie), kopie na `D:\BUMAS3`.
