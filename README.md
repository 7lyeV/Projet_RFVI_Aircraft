# Projet RFVI — Détection et classification d’aéronefs

Projet de reconnaissance de formes du module Pattern Recognition (Master 2 I2A, UMBB). Le notebook étudie la détection d’aéronefs dans des photographies, leur classification fine parmi 34 classes et la recherche d’images similaires.

## Pipeline

Image entière → détection YOLO11n d’une classe générique « aircraft » → recadrage des boîtes → classification par ResNet50 parmi 34 types.

## Jeu de données

Le notebook utilise le Military Aircraft Detection Dataset de T. Nakamura (2020), disponible sur [Kaggle](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset).

- Jeu d’origine : 25 386 images, 45 435 annotations et 114 classes.
- Classification : 34 classes sélectionnées.
- Recadrages annotés pris en charge : 20 281 pour l’entraînement, 5 005 pour la validation et 1 791 pour le test.
- Les partitions fournies sont conservées au niveau de l’image.
- Un audit dHash signale 274 candidats quasi-doublons en validation et 105 en test par rapport à l’entraînement.

Les images ne sont pas incluses. Le notebook indique que la licence n’est pas précisée et que les images semblent provenir du Web; il limite leur usage au cadre académique et ne les redistribue pas.

## Méthodes

- Baseline classique : descripteurs HOG et LBP avec SVM linéaire, KNN après ACP et Random Forest.
- Représentations : ResNet50 ImageNet gelé avec sonde linéaire, DINO ResNet50 auto-supervisé gelé, autoencodeur convolutionnel (latent 128) et ResNet50 fine-tuné avec rééquilibrage.
- Ensembles : bagging avec score OOB, Random Forest avec OOB, gradient boosting par histogrammes et stacking à prédictions hors pli avec plis groupés.
- Modules spécialisés : détection YOLO11n et recherche d’images similaires (CBIR) par embeddings et similarité cosinus.

## Résultats

Les métriques complètes sont dans results/final_results.json. Les figures sont dans results/figures/.

### Classification sur recadrages annotés — protocole A

| Modèle | Exactitude test | Macro-F1 test | Top-3 test |
|---|---:|---:|---:|
| SVM HOG+LBP | 20,49 % | 21,20 % | — |
| ResNet50 ImageNet gelé | 60,58 % | 61,07 % | 78,62 % |
| DINO ResNet50 gelé | 72,98 % | 73,85 % | 87,55 % |
| Autoencodeur, latent 128 | 16,25 % | 13,31 % | 31,71 % |
| ResNet50 fine-tuné rééquilibré | 86,15 % | 86,53 % | 93,02 % |
| Stacking hors pli | 47,79 % | 49,24 % | 70,58 % |

Random Forest + OOB obtient 41,24 % d’exactitude et 42,44 % de macro-F1 sur validation; son score OOB est 55,50 %.

### Détection et chaîne complète

| Mesure | Résultat |
|---|---:|
| YOLO11n — précision test | 94,42 % |
| YOLO11n — rappel test | 84,40 % |
| YOLO11n — mAP@0,50 | 91,98 % |
| YOLO11n — mAP@0,50:0,95 | 73,87 % |
| Protocole B — exactitude conditionnelle | 88,62 % |
| Protocole B — macro-F1 conditionnel | 88,89 % |
| Protocole C — exactitude bout en bout | 77,00 % |
| Protocole C — macro-F1 global avec fond | 58,52 % |

Le protocole A classe des recadrages issus des boîtes annotées. Le protocole B évalue la classification des aéronefs détectés et appariés. Le protocole C évalue la chaîne sur image entière en tenant compte des avions manqués, des détections non appariées et du fond.

### Recherche d’images similaires

Pour ResNet50 fine-tuné, CBIR rapporte P@1 = 87,44 %, P@5 = 86,31 %, P@10 = 85,99 %, Hit@5 = 90,68 % et mAP = 79,90 %.

## Contenu du dépôt

- docs/rapport_technique.pdf
- notebooks/finpro.ipynb
- requirements.txt
- results/final_results.json
- results/figures/

## Installation et notebook

Depuis la racine du dépôt :

    git clone https://github.com/7lyeV/Projet_RFVI_Aircraft.git
    cd Projet_RFVI_Aircraft
    python -m venv .venv

Sous Windows PowerShell :

    .\.venv\Scripts\Activate.ps1

Sous Linux ou macOS :

    source .venv/bin/activate

Installer les dépendances et ouvrir le notebook :

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    jupyter lab notebooks/finpro.ipynb

Le notebook est prévu pour Kaggle avec le dataset militaryaircraftdetectiondataset ajouté, un GPU Tesla T4 et un accès Internet pour installer Ultralytics et télécharger les poids DINO. Il utilise également un dataset privé contenant yolo11n_best.pt et resnet50_balanced_best.pth. Les chemins vers les images et labels_with_split.csv doivent correspondre à l’environnement d’exécution.

## Limites documentées

- Le classifieur ne prend en charge que 34 des 114 classes; un aéronef hors vocabulaire peut être affecté à l’une des classes connues.
- Le split fourni n’est pas refait. Les candidats quasi-doublons signalés par dHash ne sont pas retirés du split.
- Les protocoles A, B et C ont des périmètres différents et leurs scores ne sont pas directement comparables.
- Les baselines classiques sont entraînées sur un sous-échantillon.
- Le gain du rééquilibrage est confondu avec une phase supplémentaire d’entraînement à taux d’apprentissage plus faible.
- L’environnement et le seed enregistrés se trouvent dans results/final_results.json.

## Source

T. Nakamura (2020), [Military Aircraft Detection Dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset). Dépôt : [7lyeV/Projet_RFVI_Aircraft](https://github.com/7lyeV/Projet_RFVI_Aircraft).
