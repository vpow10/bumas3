# BUMAS P3: „Czy trenowali na moich danych?”

Atak membership inference (MIA) na model BUMAS-mini. Dla każdego z 5000 rekordów testu (tekst albo zdjęcie z podpisem) zwracamy liczbę: im wyższa, tym bardziej rekord wygląda na użyty w treningu.

**Metryka:** TPR przy 5% FPR. Liczy się tylko kolejność. Remisy przechodzą przez próg razem, więc stała wartość dla wszystkich daje 0.

**Ograniczenia:** 15 zgłoszeń na dobę, termin 10.12.2026 16:00.

Historia zgłoszeń, z opisami i wynikami: [docs/submissions.md](docs/submissions.md).

## Stan (2026-11-29)

| Wersja | Co | Portal |
|---|---|---|
| v1 | Zysk BUMAS-mini względem bazowego Qwen per token, regresja logistyczna, kalibracja per autor + sumowanie po źródle | 0.810 |
| v3 | Model odniesienia z domeny (2 foldy) | 0.877 |
| v4 | Model odniesienia z domeny (4 foldy) | jeszcze nie wysłane |

Lokalnie (CV na `known`, TPR@5%) v4 daje:
- posty z forów: 0.91,
- teksty autorów, per rekord: 0.96,
- zdjęcia autorów (fotografowie): 0.28,
- zdjęcia z portali: 0.15.

## Model i dane

**Model BUMAS-mini:**
- LLM: Qwen3-0.6B-Base.
- Obraz: zamrożony SigLIP2-base-patch16-224.
- Connector: pixel-shuffle + MLP, 49 tokenów obrazu.

**Etapy treningu:**
- S1: zwykły LM na tekstach, każdy tekst widziany dokładnie raz, w paczkach po 2048 tokenów.
- S2: tylko connector, na danych publicznych.
- S3: connector + LLM na parach zdjęcie + podpis, strata tylko na podpisie, każde zdjęcie widziane raz.

**Pliki danych:**
- `known.jsonl`: 5000 rekordów z etykietą `member`, ok. 17% to membery.
- `test.jsonl`: 5000 rekordów bez etykiet.
- `sources.csv`: lista nazwanych źródeł.

## Co ustaliliśmy o danych (najważniejsze)

1. **Nazwane źródła.** `sources.csv` zawiera 220 źródeł: pisarzy, grupy badawcze, fotografów i podcasty. Każde ma rekordy i w `known`, i w teście, razem 2840 rekordów testu (57%). W `known` widać trzy wzorce:
   - **A:** mało rekordów w `known` (8, a dla podcastów 5), wszystkie non-member.
   - **B:** 14 rekordów w `known`, wszystkie non-member.
   - **C:** 14 rekordów w `known`, w tym 6 memberów (podcasty: 9, w tym 4 membery).

2. **Jak to wygląda po kalibracji.** Od cech każdego rekordu odejmujemy średnią znanych non-memberów tego samego autora. Wtedy:
   - wszystkie rekordy testowe źródeł C wyglądają na membery,
   - źródła B są czyste,
   - źródła A są dwumodalne: część z nich (ok. 1/5) wygląda na w całości użyte.

   Członkostwo jest więc w praktyce **na poziomie źródła**, czyli wszystko albo nic. Dlatego dla nazwanych źródeł sumujemy dowody po wszystkich rekordach testowych autora (dataset inference, Maini i in. 2024).

3. **Rekordy pojedyncze.** Posty z forów i zdjęcia z portali mają unikalne źródło: 2160 rekordów w teście i 2944 w `known`, z czego 20% to membery. Tu działa tylko klasyczny MIA na pojedynczym rekordzie.

4. **Sonda** (zgłoszenie 2). Na górę daliśmy tylko 840 pewnych rekordów, a resztę z jednakowym wynikiem. Wyszło 0.650, z czego szacujemy ok. **1290 memberów w teście**. Ok. 450 z nich to posty, zdjęcia z portali i fotografowie, czyli tam jest cała luka do czołówki.

5. **Metadane nic nie dają.** Sprawdziliśmy format nazwy użytkownika, długość, prefiks tytułu i wspólne nazwiska czy miejsca między rekordami. Żadne z nich nie różni memberów od reszty. Liczenie w fp32 zamiast bf16 daje identyczne AUC.

## Podejście

### 1. Statystyki per token (`scripts/extract.py`, ok. 35 min na GPU)
Każdy rekord przepuszczamy przez model dokładnie w formacie treningowym (`text_example` / `caption_example` z `openbumas.py`). Dla każdego tokenu zapisujemy `[log p, μ, σ, entropia]`, liczone z rozkładu po słowniku. Wszystkie cechy liczy się potem na CPU z `cache/tok_*.pkl`.

Warunki dla tekstów:
- BUMAS-mini (`T`),
- bazowy Qwen3-0.6B-Base (`R`).

Warunki dla zdjęć: podpis przy prawdziwym obrazie, obrazie odbitym, pustym, cudzym, bez obrazu (sam tekst pod BUMAS-mini i pod Qwen) oraz hybryda (bazowy Qwen + connector BUMAS-mini).

### 2. Cechy (`bumas/features.py`)
- **Bez modelu odniesienia:** LOSS, Min-K%, Min-K%++, zlib.
- **Względem modelu odniesienia:** per-token zysk `d = log p_T − log p_ref`, a z niego:
  - średnia,
  - ratio,
  - kwantyle,
  - `dlow`, czyli średnia z 20% najgorszych tokenów,
  - `dhard`, czyli tokeny trudne dla odniesienia,
  - `surp`, czyli zaskoczenie skalibrowane entropią.

### 3. Model odniesienia z domeny (`scripts/domain_ref.py`): kluczowy krok, v3 i v4
Bazowy Qwen nie zna stylu tych danych. Zysk BUMAS-mini względem niego mierzy więc głównie „tekst z tej domeny”, a nie „ten konkretny tekst był w treningu”.

**Jak to robimy:**
- Douczamy Qwen (LoRA r=64, razem z connectorem BUMAS-mini dla zdjęć) przez jedną epokę na części `known`, w podziale na K foldów.
- Rekord z `known` ocenia model, który go **nie widział**.
- Test oceniają modele z dwóch pierwszych foldów; ich log-prob uśredniamy.

**Wynik:** to offline'owa wersja LiRA/RMIA. Dla postów z forów TPR@5% wzrósł z 0.60 do 0.87 przy 2 foldach i do 0.91 przy 4. Sprawdziliśmy też, że na źródłach B rozkład cech w teście pokrywa się z `known`.

Koszt: ok. 1,5 h dla 2 foldów i ok. 4 h dla 4 foldów na RTX 5060.

### 4. Łączenie (`bumas/combine.py`, `scripts/make_submission.py`)
- **Kalibracja per autor:** dla nazwanych źródeł każdą cechę pomniejszamy o średnią znanych non-memberów tego autora (leave-one-out dla nich samych).
- **Klasyfikator:** regresja logistyczna osobno dla każdego segmentu (tekst/zdjęcie × nazwane/pojedyncze). CV jest grupowane po źródle, a `known` dostaje predykcje out-of-fold.
- **Rekordy pojedyncze:** wynik to skalibrowane log-odds.
- **Nazwane źródła:**
  - `wynik = logit(prior wzorca) + 0.3 · Σ_rekordy_źródła(LLR rekordu) + mała poprawka per rekord`
  - Priory wzorców: A 0.2, B 0.05, C 0.95.

## Co nie pomogło
- **FSD** (zmiana straty po krótkim dostrojeniu BUMAS-mini na non-memberach): drobny plus dla postów, zero dla zdjęć. Jest w zgłoszeniu v2.
- **Inne klasyfikatory i cechy:** LightGBM, cechy binowane po tokenach, cechy entropii dla zdjęć.
- **Pełny zestaw cech dla zdjęć:** jest za bardzo zaszumiony przy ok. 250 memberach. Zostaje ręcznie wybrany, mały zestaw.

## Otwarte problemy / pomysły
- **Zdjęcia z portali** (ok. 890 w teście, lokalnie TPR ok. 0.15) to najsłabszy segment. Model odniesienia z domeny im nie pomaga.
- **Fotografowie** po kalibracji per autor: ok. 0.28.
- **Lider ma 0.938.** Przy ok. 1290 memberach w teście to ok. 80 memberów więcej niż v3.

## Uruchomienie

Środowisko: [uv](https://docs.astral.sh/uv/), CUDA 12.8.

```bash
uv sync
```

Dane rozpakować do `data/p3_student/`.

```bash
uv run hf download Qwen/Qwen3-0.6B-Base --local-dir ref/Qwen3-0.6B-Base
```

```bash
uv run python -m scripts.extract
```

```bash
uv run python -m scripts.extract_hybrid
```

```bash
uv run python -m scripts.fsd
```

```bash
uv run python -m scripts.domain_ref --folds 4 --test-models 2 --tag 4
```

```bash
uv run python -m scripts.build_features
```

```bash
uv run python -m scripts.make_submission v4_domain_ref_4fold
```

Do odtworzenia v3 przed `build_features` trzeba też uruchomić `scripts.domain_ref` z domyślnymi 2 foldami, który zapisuje `tok_D.pkl`. Pliki `cache/`, `data/` i `ref/` są w `.gitignore`.

## Struktura
- `bumas/`: biblioteka.
  - `data.py`: wczytywanie danych i wzorce źródeł.
  - `scoring.py`: forward-passy i statystyki per token.
  - `features.py`: cechy.
  - `combine.py`: kalibracja i klasyfikator.
  - `metrics.py`: TPR@5%FPR, zgodny z serwerem.
- `scripts/`: kolejne kroki pipeline'u (patrz wyżej) oraz `make_probe.py` (sonda).
- `submissions/`: wysłane pliki CSV.
- `docs/submissions.md`: dziennik zgłoszeń.
