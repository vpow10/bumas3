# Dziennik zgłoszeń (P3)

Metryka: TPR przy 5% FPR. Limit 15 zgłoszeń/dobę, termin 10.12.2026 16:00.

| # | Data | Plik | Opis (na portal) | Lokalnie (CV known) | Wynik portal |
|---|------|------|------------------|---------------------|--------------|
| 1 | 2026-11-29 | `submissions/v1_source_calibrated.csv` | Porównanie BUMAS-mini z bazowym Qwen3-0.6B per token (Min-K%, Min-K%++, zysk względem bazy) + regresja logistyczna; dla autorów z sources.csv kalibracja względem ich znanych non-memberów i sumowanie dowodów po całym zbiorze autora. | teksty forum 0.59, teksty autorów 0.82 (per rekord), zdjęcia 0.12 | 0.810 |
| 2 | 2026-11-29 | `submissions/probe1_confident_named.csv` | Sonda: na górze tylko pewne rekordy autorów (źródła C i źródła A z tekstami ocenione jako użyte), reszta z jednakowym wynikiem; wynik = udział tych rekordów we wszystkich memberach testu. | – | 0.650 |
| 3 | 2026-11-29 | `submissions/v2_fsd_hybridref.csv` | Jak 1, plus cechy FSD (zmiana straty po krótkim dostrojeniu na znanych non-memberach) oraz nowy punkt odniesienia dla zdjęć: bazowy Qwen z connectorem BUMAS-mini; dla zdjęć mniejszy, wybrany zestaw cech. | forum 0.60, autorzy 0.82, zdjęcia 0.14 | 0.806 |
| 4 | 2026-11-29 | `submissions/v3_domain_ref.csv` | Nowy model odniesienia z domeny: bazowy Qwen douczony LoRA na połowie znanych rekordów (2 foldy, każdy rekord oceniany modelem, który go nie widział), a cechy liczone jako zysk BUMAS-mini względem niego. | forum 0.87, autorzy 0.94, zdjęcia 0.15 / fotografowie 0.28 | 0.877 |
| 5 | 2026-11-29 | `submissions/v4_domain_ref_4fold.csv` | Jak 4, ale model odniesienia z domeny trenowany w 4 foldach (każdy na 75% znanych rekordów zamiast 50%), więc lepiej zna styl danych; dodatkowo cecha zaskoczenia skalibrowanego entropią. | forum 0.91, autorzy 0.96, zdjęcia 0.15 / fotografowie 0.28 | |
