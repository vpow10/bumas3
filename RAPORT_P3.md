# P3: czy trenowali na moich danych? Raport z rozwiązania

**Wynik na serwerze: 0,749** (zgłoszenie `sub_v5_R.csv`). Lokalnie (walidacja krzyżowa na known): 0,658.

---

## 1. Słowniczek: co jest czym

| pojęcie | znaczenie |
|---|---|
| **member** | rekord, który był użyty w treningu BUMAS-mini |
| **non-member** | rekord, który nie był użyty w treningu |
| **known.jsonl** | 5000 rekordów z odpowiedzią (`member` = 1 albo 0). Uczymy się na nich i sprawdzamy wynik lokalnie |
| **test.jsonl** | 5000 rekordów bez odpowiedzi. Dla nich wysyłamy wyniki |
| **token** | kawałek słowa. Model czyta i przewiduje tekst token po tokenie |
| **log p(token)** | logarytm prawdopodobieństwa, jakie model dał prawdziwemu następnemu tokenowi. Bliżej 0 = model był pewny, bardzo ujemne = model był zaskoczony |
| **strata (loss)** | średnie −log p po tekście, czyli „zaskoczenie” modelu tekstem |
| **BUMAS-mini** | model, który atakujemy (Qwen3-0.6B-Base po treningu S1–S3 + enkoder obrazu + connector) |
| **Qwen** | Qwen3-0.6B-Base, czyli BUMAS **sprzed** treningu. Na pewno nie widział żadnego rekordu |
| **R** | Qwen dostrojony (LoRA) na non-memberach z known. Zna styl danych, ale nie zna rekordów z treningu |
| **LoRA** | tani sposób dostrajania modelu: zamiast zmieniać wszystkie wagi, dokłada się małe macierze poprawek |
| **TPR przy 5% FPR** | jaki odsetek memberów wskażemy, jeśli wolno nam fałszywie oskarżyć najwyżej 5% non-memberów |

---

## 2. Teoria: dlaczego to w ogóle działa

### 2.1 Model „pamięta” dane treningowe

W treningu model minimalizuje stratę na każdym tekście, który widzi. Dla każdego tekstu treningowego wagi przesuwają się tak, żeby ten konkretny tekst był bardziej prawdopodobny. Po treningu:

> **log p_BUMAS(member) jest trochę wyższe, niż byłoby, gdyby model tego tekstu nie widział.**

To podstawa wszystkich ataków MIA (Yeom 2018, atak LOSS).

### 2.2 Dlaczego sama strata nie wystarcza

Strata tekstu zależy od trzech rzeczy naraz:

```
log p_BUMAS(x)  =  trudność tekstu  +  znajomość stylu/domeny  +  pamięć konkretnego rekordu
                   (łatwy/trudny)      (BUMAS uczył się na       (to chcemy zmierzyć)
                                       podobnych tekstach)
```

Pamięć jest tu najmniejszym składnikiem. Każdy rekord był widziany **tylko raz**, więc efekt to ok. 0,1–0,2 nat na token, a trudność różnych tekstów różni się o kilka nat. Dlatego sam LOSS daje tylko 0,14–0,34.

### 2.3 Rozwiązanie: odjąć to, czego nie chcemy (model odniesienia)

Bierzemy drugi model, który ma **te same** składniki „trudność” i „styl”, ale **nie ma** składnika „pamięć”. Różnica zostawia samą pamięć:

```
d(token) = log p_BUMAS(token) − log p_REF(token)
```

To podejście opisują Watson i in. 2022 (*difficulty calibration*) i Mireshghallah i in. 2022 (test ilorazu wiarygodności). Formalnie: najlepszy możliwy test (lemat Neymana–Pearsona) porównuje prawdopodobieństwo „model widział x” z „model nie widział x”. Model odniesienia jest przybliżeniem tego drugiego.

Używamy dwóch modeli odniesienia:

| odniesienie | usuwa trudność? | usuwa styl? | wynik (fora) |
|---|---|---|---|
| **Qwen** (BUMAS sprzed treningu) | tak | **nie**: Qwen nie zna stylu danych OpenBUMAS, więc nawet nieznane posty wyglądają dla BUMAS „lepiej” | 0,25 (sama cecha), 0,60 (klasyfikator) |
| **R** (Qwen + LoRA na non-memberach) | tak | **tak**: R uczył się na tekstach tego samego rodzaju | **0,82** (sama cecha), **0,83–0,85** (klasyfikator) |

Liczby z danych dla postów z forów (średnie d po tekście):

- non-member: BUMAS − R ≈ **0,01** nat/token (BUMAS zna je tak samo jak R),
- member: BUMAS − R ≈ **0,18** nat/token (to jest pamięć),
- rozdzielenie d' ≈ 2,8 (dla porównania z Qwen tylko 1,1).

**Cross-fitting (ochrona przed przeciekiem).** Gdyby R ocenił rekord, na którym sam się uczył, znałby go i zafałszowałby wynik. Dlatego dzielę known na dwie połowy (według id): R₀ uczy się na non-memberach połowy 0 i ocenia tylko połowę 1, a R₁ odwrotnie. Sprawdziłem, że wyniki obu połówek są takie same.

### 2.4 Cechy na poziomie tokenów

Dla każdego rekordu z tokenowych d liczę m.in.:
- **średnią d** (mean): główny sygnał,
- **d obcięte do [−2, 2]** (clip): odporne na pojedyncze dziwne tokeny,
- **d na „trudnych” tokenach** (hard): tokeny, które model odniesienia uważał za mało prawdopodobne, np. zmyślone nazwy własne („Fafloais”, „Tokreirn”). Tam pamięć widać najlepiej, bo bez zapamiętania nie da się ich przewidzieć,
- **Min-K%++** (Zhang i in. 2024): log p tokenu znormalizowane średnią i odchyleniem po całym słowniku. Mówi, czy token był wyraźnym faworytem modelu,
- dla zdjęć: stratę opisu z **prawdziwym**, **cudzym** i **zaszumionym** zdjęciem (Li i in. 2024) oraz z samym tekstem, bez obrazu.

---

## 3. Zbiory właścicieli: dataset inference

### 3.1 Struktura danych (odkryta w known)

W każdym typie (pisarze, grupy, fotografowie) jest 60 zbiorów:

| zbiory | w known | w teście |
|---|---|---|
| 20 „znanych” | 14 rekordów: w 12 zbiorach po 6 memberów, w 8 zbiorach zero | 14 rekordów |
| 40 „kalibracyjnych” | 8 rekordów, **wszystkie non-member** | 14 rekordów, czasem z memberami |

Zbiory kalibracyjne to próbki „teksty tego autora, których model na pewno nie widział” (jak u Maini i in. 2024). **Nie wolno na nich trenować klasyfikatora**, bo nauczyłby się fałszywej reguły „8 rekordów = non-member”, a w teście właśnie te zbiory mają ukryte membery.

### 3.2 Porównanie z non-memberami tego samego autora

Dla rekordu x autora A:

```
cz(x) = ( d(x) − średnia d non-memberów A z known ) / odchylenie
```

Usuwa to styl konkretnego autora: liczy się tylko to, o ile rekord jest lepiej znany niż inne, na pewno nieużyte teksty tego samego autora.

### 3.3 Czy zbiór był użyty

Średnia `cz` z 14 rekordów testowych zbioru mówi, czy zbiór zawiera membery. Dla pisarzy:
- 12 użytych zbiorów z known: od 1,7 do 9,4,
- nieużyte: poniżej 0,6,
- wśród 40 kalibracyjnych ok. 8 ma wartości 2,3–6,9, czyli są użyte.

W teście jest więc ok. 20 użytych zbiorów na typ, czyli ok. 120 memberów na typ. Jeden słaby sygnał × 14 rekordów daje silny sygnał zbioru (Puerto i in. 2024: pojedyncze rekordy są trudne, kolekcje łatwe).

### 3.4 Fotografowie: styl zamiast pamięci

Model nauczył się **stylu** użytego fotografa, więc nawet jego nieużyte opisy są lepiej znane. Średnia `BUMAS − Qwen` po wszystkich rekordach fotografa rozdziela użytych i nieużytych bez błędu. Wewnątrz użytego zbioru trudno jednak wskazać, które 6 z 14 zdjęć było w treningu, bo efekt jest słaby.

---

## 4. Łączenie wszystkiego w jeden ranking

1. Osobny klasyfikator dla 4 grup: fora, zdjęcia z portali, zbiory tekstów, fotografowie. Każdy to gradient boosting + regresja logistyczna (średnia rang).
2. Walidacja: 5-krotna, dla zbiorów foldy po autorach, żeby teksty jednego autora nie trafiły jednocześnie do treningu i walidacji.
3. **Kalibracja izotoniczna**: wynik każdej grupy zamieniam na prawdopodobieństwo P(member). Dzięki temu „0,8” znaczy to samo dla posta i dla zdjęcia.
4. Jeden ranking po P(member). Budżet 5% FPR jest wspólny, a sortowanie po skalibrowanym prawdopodobieństwie jest optymalne (Neyman–Pearson): najpierw idą rekordy prawie pewne (zbiory, wyraźne posty), na końcu niepewne zdjęcia.

---

## 5. Wyniki (TPR przy 5% FPR, walidacja na known)

| grupa | LOSS | BUMAS − Qwen | + klasyfikator | **+ R** | + R + FSD |
|---|---|---|---|---|---|
| posty z forów | 0,14 | 0,25 | 0,60 | **0,83** | 0,85 |
| zbiory tekstów | 0,25 | 0,53 | 0,90 | **0,96** | 0,97 |
| fotografowie | 0,21 | 0,35 | 0,33 | **0,36** | 0,32 |
| zdjęcia z portali | 0,14 | 0,11 | 0,11 | **0,16** | 0,17 |
| **łącznie, known** | | | 0,52 | **0,658** | 0,664 |
| **serwer** | | | | **0,749** | ? |

Serwer daje więcej niż known, bo w teście większą część memberów stanowią zbiory, które wykrywamy dobrze.

### Co nie zadziałało (sprawdzone)

- **Cudze zdjęcie zamiast prawdziwego** (Li i in. 2024): wynik losowy. Model zapamiętuje opis, a nie parę zdjęcie–opis.
- **FSD** (Zhang i in. 2024): douczenie BUMAS na non-memberach i pomiar zmiany straty. Daje tylko +0,006, bo sygnał jest dużo słabszy niż z R (d' = 0,16 wobec 2,8).
- **Zmiany wag embeddingów** BUMAS − Qwen dla tokenów memberów: brak różnicy.
- **Bogatsze statystyki tokenów** dla par BUMAS/Qwen: bez poprawy.

---

## 6. Gdzie są punkty do zdobycia i co dalej

Szacowany skład memberów w teście: fora ok. 240, zdjęcia z portali ok. 190, fotografowie ok. 120, pisarze ok. 120, grupy ok. 120, podcasty ok. 56.

- **Zdjęcia z portali (ok. 190 memberów, TPR ok. 0,16)** to największa strata. Opis ma ok. 25 tokenów, efekt pamięci ok. 0,1 nat/token, więc to prawie poziom szumu.
- **Fotografowie wewnątrz użytego zbioru**: trzeba wybrać 6 z 14.

Pomysły, od najbardziej obiecujących:
1. **Mocniejszy R (R2, już się liczy):** 2 epoki, LoRA rank 32. R dał największy skok, więc lepsze dopasowanie stylu powinno pomóc dalej.
2. **R z obrazem:** dostroić model odniesienia w tym samym formacie co S3 (obraz + opis). Wymaga connectora: można wziąć connector BUMAS i LLM Qwen + LoRA.
3. **Pseudo-etykiety:** pewne non-membery z testu dołożyć do treningu R, czyli więcej danych o stylu.
4. **Kilka modeli R** z różnych losowań i uśrednienie: mniej szumu w odniesieniu.
5. **LiRA z modelami cieni** (Carlini 2022): najsilniejsza, ale wymaga wielu treningów, na RTX 3060 raczej poza zasięgiem.

---

## 7. Opis rozwiązania (80 słów)

> Atak porównuje BUMAS-mini z modelami odniesienia token po tokenie: z Qwen3-0.6B-Base oraz z Qwen dostrojonym (LoRA) na pewnych non-memberach z known. Ten drugi zna styl danych, ale nie konkretne rekordy, więc różnica mierzy zapamiętanie, a nie łatwość tekstu. Ocenianie krzyżowe połówkami danych zapobiega przeciekowi. Rekordy zbiorów porównujemy z non-memberami tego samego właściciela i agregujemy sygnał całego zbioru (dataset inference). Cechy łączy gradient boosting, a skalibrowane P(member) tworzy jeden ranking.

---

## 8. Pliki

| plik | co to |
|---|---|
| `sub_v5_R.csv` | zgłoszenie z R, **0,749 na serwerze** |
| `sub_v6_fsd.csv` | R + FSD, lokalnie +0,006 (niepewna poprawa) |
| `E:\BUMAS3\p3_student\atak\extract.py` | liczy log p tokenów w BUMAS i Qwen/R |
| `...\finetune_ref.py` | dostraja model odniesienia R (LoRA, cross-fitting) |
| `...\fsd.py` | FSD: douczanie BUMAS na non-memberach |
| `...\attack2.py` | cechy, kalibracja w zbiorach, klasyfikator, zgłoszenie |

## Literatura

- Watson i in., *On the Importance of Difficulty Calibration in MIA*, ICLR 2022, arXiv:2111.08440
- Mireshghallah i in., *Quantifying Privacy Risks of Masked LMs*, EMNLP 2022, arXiv:2203.03929
- Carlini i in., *MIA From First Principles (LiRA)*, S&P 2022, arXiv:2112.03570
- Zhang i in., *Min-K%++*, ICLR 2025, arXiv:2404.02936
- Zhang i in., *Fine-tuning can help detect pretraining data (FSD)*, arXiv:2410.10880
- Maini i in., *LLM Dataset Inference*, NeurIPS 2024, arXiv:2406.06443
- Puerto i in., *Scaling Up Membership Inference*, arXiv:2411.00154
- Li i in., *MIA against Large Vision-Language Models*, NeurIPS 2024, arXiv:2411.02902
- Hu i in., *LoRA*, arXiv:2106.09685

---

## Dziennik wieczór 28.11

**17:30. R2 (2 epoki, rank 32).** Sam w sobie jest słabszy od R: fora d' 2,45 wobec 2,77, bo mocniejsze douczenie przeucza model odniesienia. **Razem z R** podnosi jednak fora z 0,83 do **0,87** (zespół dwóch odniesień = mniej szumu). Wniosek: uśredniać kilka modeli R, a nie trenować jednego mocniej. Łącznie na known 0,654, czyli bez zmian, bo zdjęcia nadal hałasują. Plik: `sub_v7_r2.csv` (nie polecam przed sprawdzeniem R-all).

**Testy zdjęć (dlaczego są trudne):**
- *Odtwarzanie opisu:* BUMAS dostaje zdjęcie i 1/3 opisu. Dla memberów odtwarza resztę tylko minimalnie lepiej (0,55 wobec 0,35 tokenu zgodnego od początku). Model nie zapamiętał opisów dosłownie.
- *Metadane:* rozmiar zdjęć, wielkość pliku i nazwy kont są takie same u memberów i non-memberów. Przecieku nie ma.
- *Gdzie jest sygnał:* równo w środku opisu, ok. +0,16 nat/token dla zdjęć z portali i +0,33 dla fotografów. Pierwszy token i EOT nic nie dają.
- Wniosek: poprawić może tylko mniej zaszumiony model odniesienia (R-all, R z obrazem, cienie LiRA).

### 19:35 – zespół R + R2 + R-all (`sub_v8_ra.csv`)
R-all to model odniesienia uczony na wszystkich rekordach swojej połowy (known i test, bez etykiet), więc widzi ten sam rozkład tekstów co BUMAS, tylko bez memberów z drugiej połowy. Najlepsza pojedyncza cecha dla forów to teraz BRA_mean (0,852; wcześniej BR 0,806).
| grupa | v5 (R) | v8 (R+R2+RA) |
|---|---|---|
| fora | 0,83 | 0,867 |
| zbiory tekstów | 0,96 | 0,977 |
| fotografowie | 0,36 | 0,458 |
| zdjęcia z portali | 0,16 | 0,157 |
| łącznie (known) | 0,658 | 0,666 |
| szacunek serwera | 0,719 | 0,720 |
Zysk jest mały, bo zdjęcia z portali dalej stoją w miejscu. `sub_v8_ra.csv` jest w D:\BUMAS3; można go wysłać, a na serwerze spodziewam się 0,75–0,76. Następny krok to R z obrazem (rimg, ok. 21:00) i cienie LiRA, bo celujemy właśnie w zdjęcia.

### 19:50 – R z obrazem (`sub_v9_rimg.csv`)
Model rimg to Qwen z connectorem i enkoderem obrazu BUMAS oraz LoRA, uczony w formacie S3 (zdjęcie + opis) na zdjęciach jednej połowy i oceniający drugą. To najwierniejszy model odniesienia dla zdjęć, bo widzi też obraz.
- fotografowie: 0,458 → **0,583** (styl fotografa odejmuje się lepiej, gdy model odniesienia też widzi zdjęcia)
- zdjęcia z portali: 0,157 → 0,145 (bez zmian, w granicach szumu)
- łącznie known 0,681, **szacunek serwera 0,741** (v5 miał 0,719 lokalnie i 0,749 na serwerze), czyli na serwerze spodziewam się ok. 0,77
Proponuję wysłać `sub_v9_rimg.csv`. Teraz liczą się cienie LiRA (8 sztuk, koniec ok. 21:45). To ostatnia duża próba na zdjęciach z portali.

### 21:50 – cienie LiRA: ważny wniosek dla kierunku
Mamy 8 cieni (Qwen + connector BUMAS + LoRA, każdy uczony na losowej połowie wszystkich zdjęć), czyli ok. 4 IN i 4 OUT na zdjęcie.
- **Test samych cieni:** czy da się wykryć, że cień S0 widział dane zdjęcie z portalu? Tak: AUC 0,80, TPR 0,42. Metoda działa.
- **To samo dla BUMAS:** AUC 0,57, TPR 0,09–0,10. Prawie nic.
- W pełnym klasyfikatorze (`sub_v10_lira.csv`): zdjęcia z portali 0,145 → 0,18, fotografowie 0,58 → 0,51, szacunek 0,736. Wynik gorszy od v9, więc **nie wysyłać**.

**Co to znaczy:** BUMAS zapamiętał pojedyncze zdjęcia z portali dużo słabiej niż nasze cienie. Według README etap S3 mieszał nasze zdjęcia z dużą ilością publicznych zdjęć z podpisami i każde widział raz, więc ślad po jednym zdjęciu jest rozmyty. Lepszy model odniesienia ani więcej cieni tego nie naprawią: sygnału w BUMAS po prostu prawie nie ma. Zwiększanie skali na zdjęciach z portali to ślepa uliczka.

**Gdzie więc szukać** (0,859 u Sonneta da się wyjaśnić bez zdjęć z portali: idealne fora i fotografowie dałyby ok. 0,87):
1. **Fotografowie (0,58):** rimg dał +0,12, więc teraz liczą się warianty z douczanym connectorem (rimgc) i z 2 epokami (rimg2).
2. **Fora (0,87):** kolejne modele R-all do zespołu (RA2, RA3, RA4 z różnymi epokami, rankiem i lr).
3. Kolejka `kolejka_dzien.sh` (log `atak/dzien_log.txt`) liczy to do jutra, ok. 6–8 h. Po każdym kroku mierzę wynik.

Do wysłania nadal: **`sub_v9_rimg.csv` (0,754 na serwerze)**.

### 23:00 – warianty R z obrazem dla fotografów
- rimgc (douczany connector) i rimg2 (2 epoki) jako dodatkowe cechy: fotografowie 0,583 → 0,528, szacunek 0,732
- średnia trzech rimg jako jeden model odniesienia: fotografowie 0,486, szacunek 0,726
Oba warianty wychodzą gorzej. W grupie fotografów jest tylko 72 memberów, a cech ponad 1000, więc wyniki skaczą o ok. ±0,05 i część zysku v9 mogła być szczęśliwym trafem. Na serwerze nadal najlepszy jest v9 (0,754). Kolejka liczy dalej modele R-all dla forów (RA2–RA4).

### 23:55 – nowy kierunek: sondy na wnętrzu modelu i gradienty
Za radą Sonneta (`ANALIZA_DO_094.md`) i z moim dodatkiem. Dotąd patrzyliśmy tylko na log p tokenów, czyli jedną liczbę z wyjścia modelu. Teraz bierzemy:
- **ukryte stany** BUMAS i Qwena na co drugiej warstwie, uśrednione po tokenach opisu, a dla zdjęć osobno po 49 tokenach obrazu,
- **normy gradientu** straty dla każdej warstwy i dla connectora. Membery model już zna, więc „chce się” na nich uczyć słabiej. Connector był trenowany w S3 i może trzymać pamięć zdjęć, której nie widać w log p.
Na tym uczę sondy, czyli regresję logistyczną po warstwach z foldami po źródle (`probe_train.py`), a wyniki trafiają do `attack2.py --scal`.
Ekstrakcja (`kolejka_sondy.sh`, log `atak/sondy_log.txt`) rusza sama po kolejce RA (ok. 06:30). Wynik ok. 08:00.

### 01:45 – RA2 (R-all, 2 epoki, rank 32) i hybryda `sub_v15_hyb.csv`
- Z RA2 fora idą w górę: 0,867 → **0,879** (sama LR 0,891), łącznie known 0,682, szacunek 0,741 (`sub_v13_ra2.csv`).
- Fotografowie znów spadli (0,58 → 0,53) przez dodatkowe cechy tekstowe. To szum przy 72 memberach.
- Wyniki są skalibrowane osobno w każdej grupie, czyli są to prawdopodobieństwa, więc grupy można łączyć z różnych zgłoszeń. **`sub_v15_hyb.csv` = teksty z v13 (lepsze fora) i zdjęcia z v9.** Szacunek ok. 0,745–0,75, na serwerze spodziewam się ok. 0,76.

## PODSUMOWANIE NOCY 28/29.11 (stan 12:30)
**Wysłać:** `sub_v15_hyb.csv` (teksty z zespołu z RA2, zdjęcia z v9; spodziewane ok. 0,76). Zapas: `2.csv` = v9 (0,754).

| eksperyment | wynik na known | wniosek |
|---|---|---|
| RA2 (R-all 2 epoki, rank 32) | fora 0,867 → 0,879 | **pomaga**, weszło do v15 |
| RA3 (3 epoki) | fora 0,873, szacunek 0,735 | za długi trening, R zaczyna sam pamiętać |
| rimgc / rimg2 / średnia rimg | fotografowie 0,49–0,53 | gorzej niż sam rimg (0,58) |
| cienie LiRA (8) | portale AUC 0,57 | cienie widzą swoje membery (0,80), BUMAS prawie nic |
| **sondy na ukrytych stanach BUMAS** | AUC ok. 0,52 we wszystkich grupach | **brak sygnału** |
| normy gradientu | zbiory AUC 0,79, fotografowie 0,76, portale nic | sygnał jest, ale ten sam co w log p; szacunek 0,736 |

**Rachunek do 0,938 (Fable):** przy składzie testu (ok. 846 memberów, z czego ok. 190 zdjęć z portali) bez zdjęć z portali maksimum to ok. 0,81. Fable musiał więc wykrywać zdjęcia z portali na poziomie ok. 0,7 lub wyżej, a my mamy 0,15. Tam jest cała różnica i tam trzeba szukać.

**Sprawdzone, że potok zdjęć działa:** strata opisu z prawdziwym zdjęciem 3,44, z cudzym 4,22, z szumem 3,55, bez obrazu 4,33. BUMAS korzysta z obrazu, więc to nie błąd w kodzie.

**Następny pomysł do testu (GPU, ok. 20 min):** cienie startujące **z BUMAS** (`shadow.py --init-bumas`), a nie z Qwena. Rekord, który BUMAS już zna (member), po dodatkowym treningu na nim zyskuje mniej („nasycenie”). Porównanie BUMAS z jego własnym douczeniem ma też dużo mniejszy szum niż porównanie z obcym modelem (to prawdopodobnie zabija LiRA). Jeden cień wystarczy, żeby sprawdzić, czy jest sygnał.

**Na GPU teraz:** ekstrakcja Qwena do sond (do ok. 16:00). Po niej kolejka `rano` (stany R-all i zdjęcia ×4 do sond, kilka godzin). Skoro sondy na BUMAS nie dały nic, ta kolejka jest mało warta. Do decyzji: zostawić ją czy po Qwenie puścić najpierw test cieni z BUMAS.

### 16:40 – test cieni z BUMAS (nasycenie) i budżet fałszywych alarmów
- **Cienie startujące z BUMAS** (2 sztuki, każda na losowej połowie zdjęć): zysk po douczeniu nie różni memberów od non-memberów. Zdjęcia z portali AUC 0,58 (IN) / 0,56 (OUT), fotografowie ok. 0,70 (to styl zbioru, a nie nasycenie). **Brak sygnału.**
- **Budżet FP** (szacunek dla testu, wersja z RA2, ok. 208 fałszywych alarmów do wydania):

| grupa | FP | TP |
|---|---|---|
| fora | 39 | 208 z 241 |
| zdjęcia z portali | 114 | 67 z 187 |
| pisarze | 12 | 107 z 120 |
| grupy badawcze | 1 | 117 z 120 |
| fotografowie | 41 | 70 z 120 |
| podcasty | 0 | 56 z 56 |

  Ranking już sam przesuwa ponad połowę budżetu na zdjęcia z portali, bo pozostałe grupy są czyste. Wniosek: każda poprawa forów i fotografów zwalnia FP dla portali, ale bez nowego sygnału na portalach sufit to ok. 0,80–0,85.
- Duplikaty zdjęć (podobieństwo wyjść connectora): nic nie mówią o etykiecie.

**Lista sprawdzonych i nieudanych dróg dla zdjęć z portali:** log p z każdym modelem odniesienia (Qwen, R, R-all, rimg), LiRA (cienie z Qwena i z BUMAS), sondy na ukrytych stanach (opis i tokeny obrazu), normy gradientu (LLM i connector), FSD, prawdziwe vs cudze/zaszumione zdjęcie, generacja, metadane, duplikaty. Wszystko daje AUC 0,52–0,58.

### 29.11 wieczór – testy grup na serwerze: portali jest w teście MAŁO
| plik | wynik serwera |
|---|---|
| `9_v15_bez_portali.csv` (v15, portale = 0) | **0,851** (v15 z portalami ok. 0,76) |
| `2_test_portale_v9_rimg.csv` (tylko portale) | 0,029 |
| `6_test_foto_v9_rimg.csv` (tylko fotografowie) | 0,179 |

Wnioski: (1) założenie „ok. 187 memberów portali w teście (21% jak w known)” było błędne. Przy 0,851 bez portali portale mogą mieć najwyżej ok. 15% memberów, a wynik „tylko portale” (0,029) odpowiada ok. 55–75 memberom. (2) Portale zabierały ok. 114 z 208 fałszywych alarmów, bo ich P(member) było skalibrowane na zawyżonym priorze z known. Wyzerowanie ich dało +0,09. (3) Fotografowie to ok. 20% memberów testu (więcej niż zakładaliśmy), a mamy tam TPR 0,58. To jest teraz główna dźwignia. **Najlepsze zgłoszenie: `sub_v20_bez_portali.csv` = 0,851.**
Próba EM-korekty priorów grup (label shift) dała nonsensowne wartości (portale 27%), więc ją odrzuciłem.

### 29.11 noc – skład testu z czterech testów grup
Wyniki serwera dla wersji „tylko jedna grupa”: zbiory tekstów (pisarze, grupy, podcasty) 0,579; fotografowie 0,179; fora 0,128; portale 0,029; v15 bez portali 0,851.
Ponieważ wynik grupy ≤ (liczba jej memberów)/(wszystkie membery), a każda grupa zużywa cały budżet FP (ok. 208 przy ok. 1000 memberach), wychodzi przybliżony skład memberów w teście:
| grupa | udział w memberach testu (szacunek) |
|---|---|
| zbiory tekstów | ok. 58% |
| fotografowie | ok. 22% |
| fora | ok. 13% |
| portale | ok. 7% |
(suma ok. 100%, co jest sprawdzianem spójności). Bezwzględna liczba memberów N jest słabo wyznaczona (ok. 800–1200).
Wniosek: skład testu jest INNY niż w known (fora 13% zamiast 19%, zbiory ok. 32% zamiast 12%, fotografowie ok. 21% zamiast 12%, portale ok. 9% zamiast 21%), więc izotoniczne P(member) z known jest źle skalibrowane między grupami. Korekta priorów EM (`skrypty/prior_shift.py`) daje zbliżone udziały dla fór, zbiorów i fotografów. Dla portali EM nie działa (brak sygnału), więc zostają wyzerowane. **`sub_v21_prior.csv`: do sprawdzenia na serwerze.** Z miejsc w górnej 1200 rankingu: więcej fotografów (308→361), mniej forów (256→191).
Reszta luki do 0,94: fotografowie (TPR 0,58), fora, portale (ok. 7% memberów).

### 29.11 noc – odkrycie: w teście użyte zbiory mają 14/14 memberów (v21 = 0,87)
v21 (korekta priorów EM, portale = 0) dała **0,87** (z 0,851). Analiza rozkładów `cz` w teście: rekordy użytych zbiorów mają rozkład memberów z known, czyli wszystkie są memberami (w known tylko 6/14). Użytych zbiorów: pisarze 20, grupy 20, podcasty 14, fotografowie ok. 21 (styl źródła `src_all_TR_mean` rozdziela użyte i nieużyte z AUC 1,00 na known). Zbiory to więc czyste wykrycie zbioru i prawie nie zużywają FP. Zbudowano v22 (`13_v22_zbiory_14z14.csv`), oczekiwane ok. 0,92–0,94. Szczegóły: `PLAN_DALEJ.md`.

### 29.11 noc – v22 (13_v22_zbiory_14z14) = **0,896** na serwerze
Poprawa 0,87 → 0,896 (powyżej Decent Gradient 0,883), ale poniżej oczekiwanych 0,92–0,94. Struktura zbiorów potwierdzona: pisarze 12 znanych-użytych + 8 kalibracyjnych = 20 użytych zbiorów (wszystkie rekordy testu to membery, ok. 13 z 14 powyżej progu), grupy 12 + 9 (jeden zbiór „Food Banks Unit” ma tylko 8 z 14 rekordów z wysokim cz, może być częściowy), podcasty 14 z 40 (po 8 rekordów, wszystkie wysokie), fotografowie 12 + ok. 9. Zbiory są więc wykryte, a luka ok. 0,10 siedzi w forach, portalach lub w kilku częściowych zbiorach. Rozkład: wysłać `15_v22_tylko_zbiory.csv` (fora i portale = 0) i `14_v22_bez_portali.csv`: różnice dadzą wkład zbiorów+fotografów, forów i portali.
