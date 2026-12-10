# Rezultate Livrabilul 3

Scorurile discrete sunt balanced_acc (mai mare e mai bine). Pentru diffusion scorurile și valoarea la pasul 10 sunt MAE (mai mic e mai bine). Baseline-ul este «rămâne la fel». Scorul raportat este cel de pe TEST.

| automat | baseline (test) | retea train | retea val | retea TEST | grila mare | 10 pasi | toate vecinatatile |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| life | 0.7191 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 512/512 |
| brians_brain | 0.2824 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 19681/19683 |
| forest_fire | 0.6522 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 19683/19683 |
| forest_fire_random | 0.5715 | 0.9096 | 0.9101 | 0.9078 | 0.9094 | P(0→1)=0.0493; P(1→2 fără foc vecin)=0.0110 | — |
| rule30 | 0.5278 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — |
| diffusion | 3.4562 | 0.1360 | 0.1371 | 0.1454 | 0.1336 | 0.2940 | — |
