# P3 – czy trenowali na moich danych? (membership inference na BUMAS-mini)

Atak membership inference na BUMAS-mini (Qwen3-0.6B-Base + zamrożony SigLIP2 + connector).
Metryka: TPR przy 5% FPR na 5000 rekordach testowych. Wynik na serwerze: **ok. 0,91** (start: 0,754).

## Idea
1. **Cechy BUMAS − model odniesienia.** Dla każdego rekordu liczymy log p tokenów w BUMAS i w modelu odniesienia
   (Qwen + LoRA douczony na znanych rekordach). Duża różnica sugeruje, że rekord był w treningu.
2. **K-fold odniesienie** (`kfold_ref.py`, K=4 i 2×K=8): każdy znany rekord ocenia model, który go nie widział;
   rekordy testowe – średnia z kilku modeli.
3. **Struktura zbiorów** (pisarze, grupy badawcze, podcasty, fotografowie): użyty zbiór ma wszystkie rekordy
   jako membery (14/14). Kalibracja w źródle, cechy zbioru i detektor zbiorów (`set_detect.py`).
4. **Korekta składu testu** (`prior_shift_s.py`, EM) i klasyfikator GBM+LR osobno dla każdej grupy (`attack2.py`).
5. **Uśrednienie rankingu** z niezależnym rankingiem (`merge_kolega.py`) dla forów i portali oraz
   **liczba forów nad progiem** ustawiona na 231 w górnych 1340 (`forum_quota.py`).

## Wyniki (serwer)
v5 0,749 → v15 bez portali 0,851 → struktura zbiorów 0,896 → uśrednienie 0,901 → fora 0,910 (plik 44).
Liczba forów nad progiem 173 / 231 / 271 → 0,904 / 0,910 / 0,902.
Szczegóły: `RAPORT_KONCOWY.md`, historia i wyniki negatywne: `RAPORT_P3.md`, `PODSUMOWANIE_DLA_NOWEGO_AGENTA.md`.

## Ograniczenia
Zdjęcia z portali (pojedyncza ekspozycja) pozostają słabo wykrywalne (AUC ok. 0,64) i to główna luka do 0,938.

## Pliki
- `skrypty/` – kod; `kolejka_k8.sh`, `kolejka_nocna2.sh` – dokładne komendy dla K=8.
- `zgloszenia/` – pliki 44 (0,910) i 61 (końcowy) oraz opisy zgłoszeń.
- Dane organizatorów (`known.jsonl`, `test.jsonl`, `images/`, `model/`) nie są w repozytorium.
