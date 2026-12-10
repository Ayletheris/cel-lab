# Seturile de date folosite (Livrabil 3)

Fisierele .npz nu intra in git (sunt mari), dar se regenereaza identic: `python scripts/run_l11.py` (sau `python -m cellab.cli dataset automata/examples/<nume>.json`), cu seed 0. Amprenta de mai jos se verifica cu `python scripts/check_datasets.py --check`.

Fiecare pereche este (grila la pasul t, grila la pasul t+1). Impartirea e pe simulari: o simulare intreaga e ori in train, ori in val, ori in test. Exemple din train, ca imagini: `results/train_examples/<nume>.png`.

| set | grila | simulari | pasi | seed | train | val | test | amprenta sha256 (inceput) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| brians_brain | 32x32 | 500 | 20 | 0 | 6996 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 8be1218560998568 |
| crystal | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | c6f0c7850538b2f2 |
| cyclic | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | a526be26162b8955 |
| diffusion | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 6031b6d7ccb43f8e |
| ecosystem | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | da8b857f0f6badb7 |
| epidemic | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | c48f6c714b265ddc |
| epidemic_random | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | e3097667c4e2d9e0 |
| falling_sand | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | c9214b9cf54fdeb3 |
| forest_fire | 32x32 | 500 | 20 | 0 | 6243 (350 sim.) | 1405 (75 sim.) | 1290 (75 sim.) | 938ac4944aefdee3 |
| forest_fire_random | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | d9b3f1bb4e34c2ac |
| langton | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | c7e52226f7600d46 |
| life | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 61d145f22d7bc5b5 |
| rule30 | 1x128 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | d73cb8d9fd369e70 |
| sandpile | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 8509a93165de58bb |
| schelling | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | d11738c2129a341e |
| traffic | 1x128 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | d201b9c9e326a2b6 |
| traffic_random | 1x128 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 4d4b5a82e64b660a |
| voter | 32x32 | 500 | 20 | 0 | 7000 (350 sim.) | 1500 (75 sim.) | 1500 (75 sim.) | 74ce2638e7766ff0 |
