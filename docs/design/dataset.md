# Formatul setului de date ML

Fiecare automat are un fișier `data/datasets/<nume>.npz`, salvat cu `np.savez_compressed`. Fișierul conține cheile de mai jos. Toate perechile de grile au aceeași ordine: elementul `i` din `y` este următorul pas al elementului `i` din `x`.

| Cheie | Conținut |
| --- | --- |
| `x` | Grilele curente, cu forma `(N, H, W)`. Valorile sunt întregi pentru automate discrete și `float` pentru automate numerice. |
| `y` | Grilele după un pas, cu aceeași formă și același tip ca `x`: `y[i] = step(x[i])`. |
| `sim` | Vector cu forma `(N,)`: numărul simulării din care vine fiecare pereche. |
| `split` | Vector de texte cu forma `(N,)`: `"train"`, `"val"` sau `"test"` pentru fiecare pereche. |
| `big_x`, `big_y` | Perechi de grile mai mari, folosite **doar la evaluare**; `big_y[i]` este pasul următor pentru `big_x[i]`. |
| `meta` | Un text JSON produs cu `json.dumps`, cu detaliile enumerate mai jos. |

`meta` conține aceste câmpuri:

| Câmp | Semnificație |
| --- | --- |
| `automaton_name` | Numele automatului. |
| `source` | Calea fișierului JSON din care provine automatul. |
| `states` | Stările automatului. |
| `radius` | Raza vecinătății. |
| `boundary` | `"fixed"` sau `"toroidal"`, exact valoarea din `Automaton.boundary`. |
| `kind` | `"discrete"` sau `"numeric"`. |
| `rule_kind` | `"counts"`, `"table"` sau `"numeric"`. |
| `stochastic` | `true` dacă automatul are reguli cu `prob`; altfel `false`. |
| `seed` | Seedul folosit la generare. |
| `grid_size` | Dimensiunea grilelor din `x` și `y`, în ordinea `[H, W]`. |
| `big_grid_size` | Dimensiunea grilelor din `big_x` și `big_y`, în ordinea `[H, W]`. |
| `simulations` | Numărul de simulări generate. |
| `steps` | Numărul de pași generați per simulare. |

Pentru citire, toate componentele folosesc `load_dataset(path)` din `cellab.ml.dataset`. Funcția întoarce un dicționar în care `meta` este deja decodat ca dicționar Python. `part(data, name)` întoarce perechea `(x, y)` pentru unul dintre seturile `"train"`, `"val"` sau `"test"`.

## Exemplu: două perechi Life pe grile 4 × 4

Prima grilă conține un bloc stabil. A doua conține un oscilator care trece de la orizontal la vertical, cu margine `fixed`.

```text
x[0]                y[0]
0 0 0 0             0 0 0 0
0 1 1 0             0 1 1 0
0 1 1 0             0 1 1 0
0 0 0 0             0 0 0 0

x[1]                y[1]
0 0 0 0             0 0 1 0
0 1 1 1             0 0 1 0
0 0 0 0             0 0 1 0
0 0 0 0             0 0 0 0
```

De exemplu, `sim = [0, 1]` și `split = ["train", "test"]` indică simularea și setul fiecărei perechi. Într-un fișier real, `big_x` și `big_y` conțin perechi separate pe grile mai mari.

## Refacerea seturilor principale

Din rădăcina proiectului, rulați comenzile de mai jos cu același cod și aceleași dependențe. Fiecare comandă folosește `--seed 0`, `--big-size 64` implicit și salvează în `data/datasets/<nume>.npz`. Acest director este ignorat de Git. Numerele din tabel sunt rezumatele comenzilor; celulele pe stare sunt numărate în `x` (toate cele trei subseturi laolaltă), nu în `y` sau `big_x`.

| Automat | Comanda exactă | Train | Validare | Test | Celule pe stare în `x` |
| --- | --- | ---: | ---: | ---: | --- |
| Life | `python -m cellab.cli dataset automata/examples/life.json --simulations 200 --steps 10 --size 24 --seed 0` | 1394 | 300 | 300 | 0: 904539; 1: 244005 |
| Brian's Brain | `python -m cellab.cli dataset automata/examples/brians_brain.json --simulations 200 --steps 10 --size 24 --seed 0` | 1400 | 300 | 300 | 0: 886059; 1: 127563; 2: 138378 |
| Forest Fire | `python -m cellab.cli dataset automata/examples/forest_fire.json --simulations 200 --steps 10 --size 24 --seed 0` | 1238 | 261 | 253 | 0: 933328; 1: 37351; 2: 38473 |
| Forest Fire Random | `python -m cellab.cli dataset automata/examples/forest_fire_random.json --simulations 200 --steps 10 --size 24 --seed 0` | 1400 | 300 | 300 | 0: 910257; 1: 190312; 2: 51431 |
| Rule 30 | `python -m cellab.cli dataset automata/examples/rule30.json --simulations 200 --steps 10 --size 24 --seed 0` | 1400 | 300 | 300 | 0: 102160; 1: 89840 |
| Diffusion | `python -m cellab.cli dataset automata/examples/diffusion.json --simulations 200 --steps 10 --size 24 --seed 0` | 1400 | 300 | 300 | Nu se aplică: celulele sunt valori numerice continue. |

Împărțirea se face **după simulare**: toate perechile succesive dintr-o rulare primesc același `split`. Grilele vecine în timp sunt foarte asemănătoare; dacă ar ajunge unele în train și altele în test, evaluarea ar beneficia de date aproape identice cu cele văzute la antrenare. Seedul fixează atât împărțirea simulărilor, cât și generarea grilelor. Generatorul omite perechile gol → gol, de aceea unele numere sunt sub `simulations × steps`.

`test_big` desemnează evaluarea separată pe grile mai mari, stocate în `big_x` și `big_y`; nu este o valoare în vectorul `split`. Aceste perechi provin din simulări noi (`max(1, simulations // 10)` rulări), la dimensiunea dată de `--big-size` (implicit 64). Pentru Rule 30, grila obișnuită are un rând de 96 de celule, iar cea mare un rând de 256; pentru celelalte automate, grilele sunt 24 × 24 și 64 × 64. `test_big` verifică dacă modelul învățat pe grilele obișnuite funcționează și la altă dimensiune.

## Eșantioane incluse în Git

Fișierele din `data/samples/` sunt exemple mici, generate cu aceiași parametri pentru fiecare automat: `--simulations 10 --steps 5 --size 8 --seed 0` și `--big-size 64` implicit. Comenzile exacte sunt:

```text
python -m cellab.cli dataset automata/examples/life.json --simulations 10 --steps 5 --size 8 --seed 0 --out data/samples/life_sample.npz
python -m cellab.cli dataset automata/examples/brians_brain.json --simulations 10 --steps 5 --size 8 --seed 0 --out data/samples/brians_brain_sample.npz
python -m cellab.cli dataset automata/examples/forest_fire_random.json --simulations 10 --steps 5 --size 8 --seed 0 --out data/samples/forest_fire_random_sample.npz
python -m cellab.cli dataset automata/examples/rule30.json --simulations 10 --steps 5 --size 8 --seed 0 --out data/samples/rule30_sample.npz
python -m cellab.cli dataset automata/examples/diffusion.json --simulations 10 --steps 5 --size 8 --seed 0 --out data/samples/diffusion_sample.npz
```

Pentru a vedea două perechi fără a rula generatorul: `python scripts/show_sample.py data/samples/life_sample.npz`. Înlocuiți numele fișierului pentru celelalte automate.
