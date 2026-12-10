# Rezultate Livrabilul 3

Scorurile discrete sunt balanced_acc (mai mare e mai bine). La diffusion scorurile si valoarea la pasul 10 sunt MAE (mai mic e mai bine). Baseline-ul este "ramane la fel". Scorul raportat este cel de pe TEST.

Categorii: A = locale deterministe, B = locale cu probabilitate, C = cu memorie pusa in stari, D = agenti care se misca putin, E = nelocale. La B si E coloana "statistici" este eroarea relativa dupa 50 de pasi, retea fata de simulator (vezi results/<nume>_stats.json).

| categorie | automat | baseline (test) | retea train | retea val | retea TEST | grila mare | 10 pasi / probabilitati | toate vecinatatile | statistici |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| A | life | 0.7362 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 512/512 | - |
| A | brians_brain | 0.2939 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 19683/19683 | - |
| A | forest_fire | 0.6597 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 19683/19683 | - |
| B | forest_fire_random | 0.5853 | 0.9226 | 0.9215 | 0.9226 | 0.9230 | P(0->1)=0.0501; P(1->2 fara foc vecin)=0.0103 | - | state_0 1%; state_1 2%; state_2 3% |
| A | rule30 | 0.5201 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | - |
| A | diffusion | 1.8749 | 0.0117 | 0.0114 | 0.0122 | 0.0113 | 0.0202 | - | - |
| A | cyclic | 0.8082 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | - |
| A | crystal | 0.9740 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 512/512 | - |
| A | voter | 0.9719 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 512/512 | - |
| A | sandpile | 0.4808 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | - |
| C | epidemic | 0.3879 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | - |
| B | epidemic_random | 0.3881 | 0.8000 | 0.8000 | 0.8000 | 0.8000 | dif. max. tranzitii 0.0005 | - | state_0 2%; state_1 0%; state_2 0%; state_3 0%; state_4 1% |
| D | langton | 0.1994 | 1.0000 | 0.9998 | 1.0000 | 1.0000 | 1.0000 | - | - |
| D | traffic | 0.1493 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | - |
| B | traffic_random | 0.1713 | 0.8734 | 0.8668 | 0.8797 | 0.8822 | dif. max. tranzitii 0.0176 | - | state_0 3%; state_1 82%; state_2 56%; state_3 46%; state_4 50%; state_5 50%; state_6 15% |
| D | falling_sand | 0.5171 | 0.9999 | 0.9998 | 0.9999 | 0.9999 | 0.9979 | - | - |
| E | schelling | 0.8977 | 0.9605 | 0.9630 | 0.9617 | 0.9629 | dif. max. tranzitii 0.0014 | - | segregation 1% |
| E | ecosystem | 0.1548 | 0.2586 | 0.2593 | 0.2581 | 0.2583 | dif. max. tranzitii 0.0064 | - | rabbits 4%; foxes 48% |
