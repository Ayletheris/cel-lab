# Livrabil 3 — Învățarea regulilor automatelor celulare

## Date generate

Pornim simulări cu grile aleatoare, cu densități inițiale între 10% și 60%, și salvăm perechi de grile succesive `(x, y)`, unde `y = step(x)`. Seturile acoperă Life, Brian's Brain, Forest Fire determinist și probabilistic, Rule 30 și Diffusion. Rularea completă folosește 500 de simulări a câte 20 de pași pentru fiecare automat și omite perechile gol → gol. Fiecare pereche păstrează identificatorul simulării. Generăm și grile mai mari din simulări separate pentru evaluare. Formatul NPZ și comenzile de generare sunt descrise în [dataset.md](dataset.md).

## Împărțirea pe simulări și scorul de test

Împărțim simulările în 70% train, 15% validare și 15% test. Toate perechile dintr-o simulare aparțin aceluiași set. Două generații consecutive seamănă între ele, iar o împărțire pe perechi ar putea pune grile aproape identice în train și test. Train actualizează ponderile, validarea selectează modelul, iar testul măsoară generalizarea pe simulări rezervate evaluării. Grilele mai mari verifică separat transferul la alte dimensiuni.

## Rețeaua

```text
Grilă H × W, C canale
  ↓ Conv2d (2r+1) × (2r+1), C → 32 + ReLU
  ↓ Conv2d 1 × 1, 32 → 32 + ReLU
  ↓ Conv2d 1 × 1, 32 → C
Predicție H × W, C canale
```

Pentru stări discrete, intrarea are câte un canal one-hot pe stare, iar ieșirea are câte un logit pe stare. Diffusion folosește un singur canal numeric. Prima convoluție citește vecinătatea de rază `r`, iar convoluțiile 1 × 1 combină rezultatele la fiecare celulă. Aceleași ponderi se aplică peste tot și straturile nu depind de o dimensiune fixă a grilei. Padding-ul păstrează dimensiunea și respectă frontiera automatului, circulară sau fixă cu zero.

## Antrenarea

Folosim Adam și cross-entropy pentru stări discrete, respectiv MSE pentru Diffusion. Pentru regulile discrete deterministe, ponderăm clasele rare cu inversul rădăcinii frecvenței lor relative pentru a le crește contribuția la pierdere. Pentru regulile cu `prob`, cross-entropy rămâne neponderată. Ponderarea ar modifica distribuția pe care modelul este încurajat să o estimeze și ar distorsiona probabilitățile de tranziție. Salvăm modelul cu cea mai mică pierdere pe validare și oprim antrenarea după numărul configurat de epoci consecutive fără îmbunătățire.

## Rezultate

Tabelul complet include train, validare, test, grile mari, verificarea pe mai mulți pași și testele exhaustive. Mai jos sunt coloanele de test. Baseline-ul copiază grila curentă. Pentru automatele discrete raportăm balanced accuracy, media acurateților pe stări. Pentru Diffusion raportăm MAE, unde o valoare mai mică este mai bună. [Tabelul complet](../../results/tabel.md)

| Automat | Baseline pe test | Rețea pe test |
| --- | ---: | ---: |
| Life | 0.7191 | 1.0000 |
| Brian's Brain | 0.2824 | 1.0000 |
| Forest Fire | 0.6522 | 1.0000 |
| Forest Fire Random | 0.5715 | 0.9078 |
| Rule 30 | 0.5278 | 1.0000 |
| Diffusion (MAE) | 3.4562 | 0.1454 |

![Life — acum, rețea, simulator și greșeli](../../results/life_example.png)

![Life — pierderea pe train și validare](../../results/life_loss.png)

![Life — predicție iterată pe 10 pași](../../results/life_rollout.png)

## Interpretare

- **Life și Forest Fire determinist.** Rețeaua a învățat complet regula locală în verificarea exhaustivă, cu 512/512, respectiv 19.683/19.683 vecinătăți corecte.
- **Brian's Brain.** Acuratețea pe celule este 100% pe train și test și puțin sub 100% pe validare și grila mare. Verificarea exhaustivă găsește două greșeli din 19.683 de vecinătăți. Acuratețea perfectă pe train indică faptul că tiparele greșite nu au fost întâlnite la antrenare. [Raportul Brian's Brain](../../results/brians_brain.json)
- **Forest Fire Random.** Modelul estimează 4,93% pentru apariția unui copac într-o celulă goală și 1,10% pentru aprinderea unui copac fără foc vecin, aproape de valorile de 5% și 1% din simulator.
- **Rule 30.** Rețeaua locală are 100% pe test când vede vecinii, iar experimentul pe coloana centrală folosește numai istoricul centrului și generalizează slab.

### Predicția coloanei centrale din Rule 30

În Life, rețeaua vede toată vecinătatea necesară pentru calcularea stării următoare și clasifică corect toate cele 512 vecinătăți. Și pasul local din Rule 30 este determinist și se reduce la opt triplete. În experimentul pe coloana centrală, rețeaua primește doar ultimii `k` biți din centru. Celulele din stânga și din dreapta lipsesc din intrare. Pentru `k = 16`, acuratețea este 76,8% pe train și 49,8% pe test. Clasa majoritară din train obține 48,9% pe test, iar clasa majoritară din porțiunea de test reprezintă 51,1% din acea porțiune. Pentru `k = 64`, acuratețea este 100% pe train și 46,9% pe test. Diferența indică supraînvățare în acest experiment.

Coloana centrală este un șir determinist. Stephen Wolfram a formulat trei probleme despre șirul infinit, privind periodicitatea, frecvența celor doi biți și costul de calcul al celui de-al `n`-lea bit. Scorurile noastre măsoară generalizarea unui model cu istoric finit. [Wolfram Rule 30 Prizes](https://rule30prize.org/)

Experimentul se rulează din rădăcina proiectului cu `python -m cellab.ml.rule30_center` după instalarea dependențelor opționale ML. Ferestrele se împart cronologic în 70% antrenare, 15% validare și 15% test, după poziția bitului țintă. Ferestrele vecine de la granița seturilor pot împărți biți din trecut. În [rezultate](../../results/rule30_center.json), `majority_baseline` prezice mereu bitul majoritar din antrenare, iar `majority_fraction` arată frecvența clasei majoritare din fiecare segment.

### Experimente de control pe Life

Cu rază 0, filtrul 1 × 1 vede doar starea celulei curente. Pe TEST, rețeaua obține 71,9141%, exact cât baseline-ul care copiază grila. Cu rază 1 și același volum de date, rețeaua obține 100%. Două celule cu aceeași stare pot avea rezultate diferite în funcție de numărul de vecini vii, iar filtrul 1 × 1 nu le poate distinge.

Cu rază 1, am testat subseturi incluse unul în altul, de 10, 50, 200, 1.000 și 1.394 de perechi de train. Fiecare model primește exact 2.000 de actualizări Adam, cu loturi de 16 perechi trase cu înlocuire din subsetul său. Măsurăm ultimul model pe aceleași 300 de perechi TEST. Balanced accuracy ajunge la 99,9978% cu 10 perechi și la 100% pentru toate mărimile începând de la 50. Zece perechi de grile 24 × 24 furnizează deja 5.760 de ținte la nivel de celulă. Scorurile arată cât a fost suficient pentru această selecție și acest TEST. [Rezultatele complete](../../results/control.json)

![Life — efectul vecinilor și al numărului de perechi de antrenare](../../results/data_size.png)

Pentru reproducere, rulați din rădăcina proiectului.

```sh
python -m cellab.cli dataset automata/examples/life.json --simulations 200 --steps 10 --size 24 --seed 0 --out data/datasets/life_control.npz
python -m cellab.ml.control data/datasets/life_control.npz
```

## Toate automatele din lista profei

### Memoria pusa in stari (Epidemic)

Reteaua vede doar grila de acum. Daca o celula bolnava ar avea o singura stare I, din grila nu s-ar vedea de cate ture e bolnava, deci nici reteaua, nici simulatorul n-ar sti cand trece in R. De aceea fiecare tura are starea ei: I1, I2, I3, apoi R. O celula sanatoasa se imbolnaveste daca are cel putin 2 vecini in I1, I2 sau I3 adunati (`"count": [1, 2, 3]` in JSON). Asa tot ce trebuie tinut minte se vede in grila, iar reteaua invata regula ca la Life.

Varianta `epidemic_random` are sansa 0.3 de infectare. Acolo comparam, pe test, cat de des trece fiecare stare in fiecare stare in simulator si cat zice reteaua (cheia `transitions` din rezultate).

### Falling Sand: ce raza trebuie

O particula se muta o singura celula, dar cine castiga o celula pe care o vor doua particule depinde si de vecinii lor. Am incercat raza 2 si raza 3 (200 de simulari x 10 pasi, grila 24 x 24, 30 de epoci): amandoua dau ~98,9% balanced accuracy pe test, fata de 48% pentru "ramane la fel". Am pastrat raza 2, cea mai mica. Apa de la suprafata curge stanga-dreapta la nesfarsit, deci o grila cu apa nu ajunge niciodata stabila; comanda `stable` se foloseste doar pe nisip.

### Reteaua pentru toate tipurile

Fata de reteaua de la Livrabilul 3, `CellNet` are acum trei optiuni, luate din meta-ul setului de date:

- **raza r**: in loc de un singur filtru (2r+1) x (2r+1) punem r straturi mici de 3 x 3 unul dupa altul. La raza 1 reteaua e exact ca inainte (1.730 de parametri la Life). La Traffic (raza 5) sunt 5 straturi.
- **automate 1D** (Rule 30, Traffic): straturi de 1 x 3, ca sa nu se uite in sus si in jos pe o grila cu o singura linie.
- **vedere pe toata grila** (Schelling, ecosistem): dupa straturile locale calculam media pe toata grila si o lipim la fiecare celula. Asa reteaua "stie" de exemplu cate locuri libere sunt in total.

Pentru automatele aleatoare, `sample_step` alege starea fiecarei celule la intamplare, dupa probabilitatile date de retea, in loc sa ia starea cea mai probabila.

### Evaluare pe statistici (automatele aleatoare si nelocale)

La Schelling sau la ecosistem nicio retea nu poate ghici exact unde se muta un agent. Rulam simulatorul si reteaua singure, cate 50 de pasi, din aceleasi 20 de grile de start din setul de test (reteaua alege fiecare celula dupa probabilitatile ei, cu `sample_step`) si comparam numerele de la final. Rularea de proba (200 de simulari x 10 pasi, grila 24 x 24, 30 de epoci) a dat:

| automat | statistica | simulator | retea | eroare relativa |
| --- | --- | ---: | ---: | ---: |
| Schelling | segregare | 0.808 | 0.850 | 4% |
| Forest Fire Random | copaci | 118.6 | 121.6 | 3% |
| Forest Fire Random | foc | 19.9 | 21.6 | 9% |
| Ecosistem | iepuri | 78.9 | 48.3 | 39% |
| Ecosistem | vulpi | 13.6 | 37.1 | 172% |

Limita reala: reteaua alege fiecare celula separat, deci nu stie ca numarul de agenti trebuie sa ramana acelasi. La Schelling numarul mediu de agenti a alunecat de la 513.5 la 492.5 in 50 de pasi, iar o rulare din 20 a pierdut toti agentii (de aici banda care coboara la 0 in grafic). La ecosistem reteaua nu reproduce dinamica: un animal se misca, mananca si face un pui oriunde in grila, intr-o ordine aleatoare, iar reteaua vede doar vecinii si o medie pe grila. Rezultatele sunt in `results/<nume>_stats.json` si `results/<nume>_stats.png`; comanda este `python -m cellab.ml.statistics models/schelling.pt data/datasets/schelling.npz`.

### Grile mari (antrenat pe 24 x 24, rulat pe 1024 x 1024)

Reteaua nu are straturi care depind de marimea grilei, deci o antrenam pe grile mici si o folosim pe orice marime. `python -m cellab.ml.big_grids` ia 5 grile random pentru fiecare marime (64, 128, 256, 512, 1024; la Rule 30 lungimi de 1.000, 10.000 si 100.000) si compara un pas facut de retea cu unul facut de simulator. Life, Forest Fire si Rule 30 raman la 100% pe toate marimile, iar Brian's Brain la peste 99,99%. O grila Life de 1024 x 1024 rulata 50 de pasi doar de retea iese identica cu cea din simulator (0 celule gresite). Pe CPU reteaua e de 2-3 ori mai lenta decat simulatorul (0,23 s fata de 0,10 s pe pas la 1024 x 1024), pentru ca simulatorul numara doar vecinii, iar reteaua face 32 de canale pe celula. Rezultatele: `results/big_grids.json` si `results/big_grids_*.png`.

### Rularea mare pe Kaggle (GPU)

Codul merge si pe placa video: `train` si `scripts/run_l11.py` au optiunea `--device` (`auto`, `cpu` sau `cuda`; `auto` alege `cuda` daca exista). Pe CPU rezultatele raman exact ca inainte. Notebook-ul [notebooks/kaggle_train.ipynb](../../notebooks/kaggle_train.ipynb) cloneaza repo-ul, ruleaza `run_l11.py --device cuda`, statisticile si grilele mari, apoi pune `results/` si `models/` intr-o arhiva. Pasii pe kaggle.com: cont verificat cu telefonul, New Notebook, File -> Import Notebook, in Settings Accelerator = GPU si Internet = On, apoi Save Version -> Save & Run All.

### Tabelul final, pe categorii (rularea completa)

Rularea completa (`python scripts/run_l11.py`: 500 de simulari x 20 de pasi, grila 32 x 32, pana la 50 de epoci) pe toate cele 18 automate este in [results/tabel.md](../../results/tabel.md). Pe scurt:

- **A. locale, deterministe** (life, brians_brain, forest_fire, cyclic, crystal, voter, rule30, sandpile): 100% pe TEST, pe grila mare si dupa 10 pasi rulati doar de retea. La Life, Crystal si Voter toate cele 512 vecinatati 3 x 3 sunt corecte. Diffusion (numeric): MAE 0.012 pe TEST, fata de 1.87 la baseline.
- **B. locale, cu probabilitate** (forest_fire_random, epidemic_random, traffic_random): scorul pe celule nu poate fi 100%, dar reteaua invata probabilitatile: Forest Fire da P(0->1) = 0.0501 si P(1->2) = 0.0103 (in JSON: 0.05 si 0.01), iar la Epidemic Random diferenta maxima fata de simulator e 0.0005. Statisticile dupa 50 de pasi sunt la 1-3% de simulator. La traffic_random erorile pe vitezele rare (cateva masini) sunt mari, dar numarul de celule goale (adica de masini) e la 3%.
- **C. cu memorie** (epidemic): 100%, pentru ca turele sunt stari.
- **D. agenti care se misca putin** (langton, traffic, falling_sand): 99.99-100%, si dupa 10 pasi.
- **E. nelocale** (schelling, ecosystem): Schelling iese bine pe statistici (segregarea la 1% de simulator). Ecosistemul nu: iepurii ies la 4%, dar vulpile la 48%. E limita retelei care vede doar vecinii si o medie.
