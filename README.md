# CelLab

Simulator de automate celulare. Descrii automatul intr-un fisier JSON si programul il ruleaza.
Proiect la Inteligenta Artificiala, anul 3, semestrul 1.

Echipa: Ayletheris, Dragos56, denys123456

## Foldere

| Folder | Ce e in el |
|---|---|
| `cellab/core/` | motorul: grila, vecini, reguli, un pas de simulare |
| `cellab/io/` | citirea fisierului JSON, salvarea si restaurarea starii |
| `cellab/questions/` | raspunsurile la intrebari (stare dupa N, stabil, numar celule, ciclu) |
| `cellab/cli/` | comenzile din terminal |
| `cellab/nl/` | parserul de limbaj natural (Livrabil 4) |
| `cellab/ml/` | dataset si retea neuronala (Livrabil 3) |
| `cellab/gui/` | interfata grafica |
| `automata/examples/` | automate gata facute (Life, Brian's Brain, Rule 30, Forest Fire...) |
| `schemas/` | schema fisierului JSON |
| `data/datasets/` | date generate (nu intra in git) |
| `tests/` | teste |
| `docs/design/` | explicatii despre cum e facut proiectul |
| `docs/ai-logs/` | conversatiile cu AI-ul (se cer la predare) |
| `scripts/` | scripturi ajutatoare |

## Instalare

Prima data (Windows, PowerShell):

```
git clone https://github.com/Ayletheris/cel-lab.git
cd cel-lab
python -m venv .venv
.\.venv\Scripts\python.exe scripts/install.py
.\.venv\Scripts\python.exe -m pytest -q
```

Pe macOS/Linux folosește `.venv/bin/python` în loc de `.\.venv\Scripts\python.exe`.

Daca vrei sa rulezi doar testele pt citire, stare si salvare:

```
.venv\Scripts\python -m pytest tests/io/ -q
```

## Livrabil 3

Din rădăcina proiectului, activează mediul virtual cu `.\.venv\Scripts\Activate.ps1`
în PowerShell sau `source .venv/bin/activate` pe macOS/Linux. Pentru instalarea
proiectului cu dependențele ML poți folosi și `python scripts/install.py`.

### Fluxul complet pe Life și rularea rapidă

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib
python -m cellab.cli dataset automata/examples/life.json
python -m cellab.cli train data/datasets/life.npz
python -m cellab.cli evaluate models/life.pt data/datasets/life.npz
python scripts/run_l11.py --quick
```

Ultima comandă pornește singură demo-ul pentru toate cele șase automate. Comenzile
de dataset, train și evaluate arată separat pașii pentru Life. Scriptul scrie
datele, modelele, imaginile și tabelul. Comenzile de mai sus pot suprascrie
rezultatele din `results/`. Pentru prezentare folosiți directorul separat de
mai jos. Fără `--quick` rulează experimentul complet.
Poți selecta automate cu `--only life rule30`. Rezultatele pe test folosesc
balanced accuracy, iar Diffusion folosește MAE.

### Verificarea Livrabilului 3

Rulează comanda din rădăcina proiectului, cu mediul virtual activ și dependențele ML instalate.

```sh
python -m pytest -q tests/ml/test_l3_end_to_end.py
```

Testele rulează comenzile `dataset`, `train` și `evaluate` în directoare
temporare și verifică scorurile pe TEST, probabilitățile și istoricul antrenării.

### Demo la laborator — 5 minute

Porniți `python scripts/run_l11.py --quick --output-root .venv/l3-demo` în timp ce
vorbiți. Opțiunea păstrează rezultatele complete din repository pentru prezentare
și scrie rularea rapidă în `.venv/l3-demo/results/`. Rularea rapidă folosește
mai puține simulări și epoci, deci produce alte scoruri. Pentru demo este
suficientă această comandă după instalare.

| Timp | Cine | Ce arată |
| --- | --- | --- |
| 0:00–1:30 | Date | Pornește demo-ul. Explică perechile de generații, împărțirea pe simulări și rolul setului de test. |
| 1:30–3:00 | Rețea | Arată [schema straturilor](docs/design/ml.md#rețeaua) și [imaginea Life](results/life_example.png) cu panourile „acum”, „rețea”, „simulator” și „greșeli”. Explică verificarea Life pe toate cele 512 vecinătăți, cu 512/512 corecte în rularea completă. |
| 3:00–5:00 | Evaluare | Compară baseline-ul cu rețeaua pe TEST în [tabel](results/tabel.md). Arată că Forest Fire Random estimează circa 5% și 1%. Încheie cu Rule 30 central. Scorurile din cerința de demo sunt 67% pe train și 49% pe test. [Rularea salvată](results/rule30_center.json) pentru 16 biți are 76,8% și 49,8%. În ambele cazuri, diferența indică supraînvățare. |

### Toate automatele din lista profei

Pe langa cele sase de mai sus, reteaua merge acum pe 18 automate, pe categorii:

| Categorie | Automate | Cum le facem |
| --- | --- | --- |
| A. locale, deterministe | life, brians_brain, forest_fire, cyclic, crystal, voter, rule30, diffusion, sandpile | fisiere JSON |
| B. locale, cu probabilitate | forest_fire_random, epidemic_random, traffic_random | reteaua invata probabilitatile |
| C. cu memorie | epidemic | fiecare tura de boala e o stare (I1, I2, I3) |
| D. agenti care se misca putin | langton, traffic, falling_sand | reguli `"type": "agent"`, agentul si directia/viteza lui sunt stari |
| E. nelocale | schelling, ecosystem | reteaua vede si media pe grila; evaluare pe statistici |

Demo cu cate un automat din fiecare categorie (cateva minute pe CPU):

```
python scripts/run_l11.py --quick --demo --output-root .venv/l3-demo
```

Alte comenzi: `python -m cellab.ml.statistics models/schelling.pt data/datasets/schelling.npz`
(simulator fata de retea pe statistici), `python -m cellab.ml.big_grids` (grile pana la 1024 x 1024),
`python scripts/show_ecosystem.py` (iepuri si vulpi in timp). Rularea mare pe GPU se face pe Kaggle,
cu [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb).

[Documentația ML](docs/design/ml.md) explică datele, antrenarea și rezultatele.
Conversațiile cu AI folosite la livrabil se păstrează în [docs/ai-logs](docs/ai-logs/).

## Demo pentru laborator (Livrabil 2)

```
.venv\Scripts\python scripts/demo_l6.py
```

Pentru Game of Life, Brian's Brain si Forest Fire arata:
descrierea din JSON, generatia curenta, generatia noua dupa reguli,
salvarea, restaurarea si continuarea simularii.

## Rulare din terminal

```
.venv\Scripts\python -m cellab.cli run automata/examples/game_of_life.json --generations 20 --seed 1 --show
```

- `--generations N` = cate generatii
- `--seed S` = seed pt partile aleatoare (acelasi seed = acelasi rezultat)
- `--show` = arata generatiile in text (la Rule 30 cate un rand pe generatie)
- `--checkpoint-interval K` = pastreaza si salveaza din K in K generatii (`1` = toate)
- `--no-save-intermediate` = salveaza doar starea finala
- `--output-dir folder` = unde se salveaza (implicit `saves/`)

La final starea se salveaza in `saves/<nume-automat>-gen<N>.npz`. Ca sa continui de acolo:

```
.venv\Scripts\python -m cellab.cli run automata/examples/game_of_life.json --generations 20 --resume saves/game-of-life-gen20.npz
```

Starea finala se salveaza cu tot cu generatorul aleator, deci continuarea iese la fel ca o
rulare fara pauza, chiar si la automatele cu probabilitati. Generatiile intermediare nu au
generatorul, deci la automatele cu probabilitati continuarea de la ele iese diferit.

Daca dai doar fisierul, fara comanda, se afiseaza parametrii experimentului:

```
.venv\Scripts\python -m cellab.cli automata/examples/life_random.json --generations 200 --seed 7 --no-save-intermediate
```

## Alte comenzi

Toate primesc fisierul JSON si optiunile de mai sus.

| Comanda | Ce face |
|---|---|
| `validate fisier.json` | verifica fisierul si arata problemele |
| `state-after fisier.json --generations N` | Q1: starea dupa N generatii |
| `count fisier.json --generations N` | Q4: cate celule din fiecare stare sunt dupa N generatii |
| `stable fisier.json [--max-steps K]` | Q2: de la ce generatie grila nu se mai schimba |
| `cycle fisier.json [--max-steps K]` | Q5: daca intra intr-un ciclu, de unde si cat de lung e |

Exemplu:

```
.venv\Scripts\python -m cellab.cli cycle automata/examples/life.json
```

Q2 si Q5 nu merg la automatele cu probabilitati: acolo daca o grila se repeta nu inseamna
ca de acum se repeta totul.

## Cum adaugi un automat nou

1. Copiezi un fisier din `automata/examples/` (de ex. `game_of_life.json`).
2. Schimbi grila, starile, regulile si `init`. Formatul e explicat in [docs/design/format.md](docs/design/format.md).
3. Verifici: `.venv\Scripts\python -m cellab.cli validate fisierul_tau.json`
4. Rulezi: `.venv\Scripts\python -m cellab.cli run fisierul_tau.json --generations 10 --show`

## Din cod (Python)

Citesti un automat si faci un pas:

```python
from cellab.core.step import step
from cellab.io import load_automaton, load_initial_state

automaton = load_automaton("automata/examples/life.json")
state = step(automaton, load_initial_state(automaton))
```

Pe scurt, ce mai e disponibil:

- `load_automaton_from_text(text)`: la fel ca `load_automaton`, dar din text JSON.
  Daca ceva e gresit, da `ValueError` cu un mesaj scurt.
- `validate(automaton)`: lista cu probleme (`Eroare:` / `Avertisment:`). Lista goala = totul e ok.
  Daca lipsesc valori, se folosesc cele implicite (50x50, margine wrap, Moore cu raza 1)
  si primesti un avertisment.
- `load_initial_state(automaton, source)`: starea de start, dintr-o matrice, din text cu `.` si `#`
  sau dintr-un fisier. Fara `source` foloseste `init` din JSON.
- `init` din JSON poate fi si generat: random cu procente si seed, o celula in centru,
  un tipar pus la o pozitie sau grila goala. Exemple: `life_random.json`, `rule30_center.json`,
  `life_glider.json`, `life_empty.json`.
- `automaton.experiment`: parametrii rularii. Implicit `N=100`, `seed=0`, `save_intermediate=True`,
  `checkpoint_interval=10`, `output_dir="saves"`. Pot veni din JSON, din cod sau din terminal;
  ce dai in terminal bate ce e in fisier.
- `save_state(state, automaton, cale)`: salveaza starea intr-un fisier `.npz`.
  Nu suprascrie un fisier existent decat cu `overwrite=True`.
- `load_state(cale, automaton)`: incarca starea inapoi si verifica sa se potriveasca cu automatul.
- Pt automate cu probabilitati: dai acelasi generator la `step`, la `save_state(..., rng=rng)`
  si la `load_state(..., rng=rng)`, ca sa continue exact la fel.
- `GenerationStore`: tine generatiile (`add`, `get`, `count`, `last`), toate sau din K in K.
- `run(automaton, state, experiment)`: ruleaza N generatii si le pune in `GenerationStore`.

Reguli scrise direct in cod (formatul intern al motorului):

- Voter: `{"condition": {"more_than": [1, 0]}, "next_state": 1}`
- in `condition` merg `all` / `any` cu liste de conditii, sau `{"neighbor_state": 1, "at_least": 2}`;
  mai sunt `at_most`, `exact` si `between: [min, max]` (cu capete incluse)
- Cyclic cu 3 stari:

```json
{"condition": {"neighbor_state": {"next_mod": 3}, "at_least": 2}, "next_state": {"next_mod": 3}}
```

`next_mod` inseamna `(starea_curenta + 1) % k`. Starile la Cyclic sunt de la `0` la `k - 1`.

## Mai multe detalii

In `docs/design/`: `format.md` (fisierul JSON), `initial-state.md`, `generated-state.md`,
`experiment.md`, `saved-state.md`, `generation-store.md`, `run.md`, `viteza.md`.
