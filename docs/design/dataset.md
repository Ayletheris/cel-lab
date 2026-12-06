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
