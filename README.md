# Copilote de veille réglementaire CIR/CII

Projet industriel ESISA x Leyton CognitX — Sujet 3, Groupe G18.

## Problème métier

Les consultants qui accompagnent les entreprises au titre du Crédit d’Impôt
Recherche (CIR) et du Crédit d’Impôt Innovation (CII) doivent suivre des
évolutions publiées par des sources officielles françaises, en distinguer les
changements réellement utiles du bruit, puis les transmettre aux bons profils.
Le volume et la variété des publications rendent cette veille continue
difficile à effectuer manuellement.

Le projet construit un copilote qui collecte des publications officielles selon
leurs conditions d’utilisation, conserve leurs versions, détecte les
changements, propose une criticité et un routage, puis prépare des alertes et
des synthèses périodiques. Chaque résultat doit être traçable jusqu’au texte
source exact, à son URL et à sa date de publication. L’IA propose et classe ;
un consultant décide si une alerte est « Pertinent » ou « Faux positif ».

Les URL et modalités d’accès exactes des sources sont documentées dans
[`docs/metier_cir_cii.md`](docs/metier_cir_cii.md) et doivent être vérifiées
avant d’activer la collecte. Les données de démonstration sont fictives ou
anonymisées ; aucun profil ni contenu client réel ne doit être utilisé.

## Équipe G18

| Membre | Rôle ML | Rôle ingénierie |
| --- | --- | --- |
| Makhoukh Youssef | Évaluation ML, explicabilité et Active Learning | Chef de projet, architecture et intégration bout-en-bout |
| Mouad Bouhlal | Prétraitement NLP et similarité sémantique par embeddings | Collecte conforme aux CGU et diff technique |
| Nada Guennoun | Guide d’annotation, dataset collectif, modèles de criticité et calibration des seuils | Comparaison baseline TF-IDF + Logistic Regression/XGBoost et CamemBERT |
| Asmae Ouedghiri | Routage multi-label et sémantique | Synthèse périodique sourcée et tableau de bord Streamlit |

## Arborescence

```text
.
├── .env.example                 # Modèle local de configuration, sans secret
├── .github/
│   └── copilot-instructions.md  # Conventions persistantes pour Copilot
├── data/
│   ├── raw/                     # Corpus fictif et contenus bruts conformes
│   ├── processed/               # Données préparées et gabarits d’annotation
│   └── veille.db                # Base SQLite locale, créée à l’exécution
├── docs/
│   ├── architecture.md          # Architecture, contrats et schéma SQLite
│   ├── annotation_guide.md      # Guide partagé d’annotation
│   └── metier_cir_cii.md        # Glossaire métier et accès aux sources à vérifier
├── reports/                     # Métriques et rapports d’évaluation
├── src/
│   ├── ingestion/               # Collecte et persistance des versions
│   ├── diff/                    # Détection et structuration des changements
│   ├── ml/                      # Entités, criticité, routage, explicabilité
│   ├── synthesis/               # Synthèses contrôlées et sourcées
│   └── app/                     # Tableau de bord et feedback consultant
├── requirements.txt             # Dépendances Python du projet
└── README.md
```

La base SQLite et les données potentiellement volumineuses sont des artefacts
locaux, pas des fichiers à commiter. Les frontières de modules et les contrats
partagés sont décrits dans [`docs/architecture.md`](docs/architecture.md).

## Installation locale

Prérequis : Python installé et accès aux dépendances Python du projet.

Dans PowerShell, depuis la racine du dépôt :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Dans un shell POSIX, les commandes équivalentes sont :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Renseigner localement les paramètres nécessaires dans `.env`. Ne jamais
commiter `.env`, des clés, des données clients ou des poids de modèles.
Les identifiants API sont laissés vides dans le modèle ; les modalités d’accès
et les URLs officielles doivent être validées avant toute connexion. Pour
PyTorch, choisir une installation compatible avec le matériel et
l’environnement cible si la configuration standard ne convient pas.

## Exécution locale

Le pipeline est un orchestrateur **hors ligne en rejeu** du corpus JSON ; la
collecte en ligne est gérée séparément par `src/ingestion/collector.py`.
Exemple de rejeu fictif avec génération d’un brouillon de synthèse (les bornes
de publication sont déduites de la base si elles ne sont pas précisées) :

```bash
python -m src.pipeline \
  --corpus data/raw/sample_corpus_fictif.json \
  --db-path data/veille.db \
  --generate-synthesis \
  --reports-dir reports
```

La CLI expose également `--model-path`, `--method tfidf|embedding`,
`--threshold`, `--date-debut` et `--date-fin` ; les deux dates de synthèse
sont inclusives. Consulter `python -m src.pipeline --help` pour le détail.
Le tableau de bord se lance avec :

```bash
streamlit run src/app/dashboard.py
```

L’expérience CamemBERT optionnelle est documentée dans
[`docs/camembert_kaggle.md`](docs/camembert_kaggle.md) et s’exécute avec le
module [`src/ml/camembert_kaggle.py`](src/ml/camembert_kaggle.py), par exemple :

```bash
python -m src.ml.camembert_kaggle \
  --input data/processed/annotations.csv \
  --output-dir reports \
  --model-dir models/camembert \
  --seed 42 \
  --max-fpr 0.05
```

CamemBERT exige un jeu annoté suffisamment grand et un accès autorisé aux
poids/tokenizer ; ne pas l’exécuter sur les exemples fictifs pour tirer une
conclusion de performance industrielle.

## Feuille de route

| Jalon | Objectif |
| --- | --- |
| **M1 — MVP bout-en-bout** | Collecte conforme sur un périmètre vérifié, persistance SQLite, diff, baseline simple, alertes sourcées, feedback humain et premier tableau de bord. |
| **M2 — ML avancé & mi-parcours** | Dataset annoté, comparaison des modèles de criticité, embeddings et routage, évaluation commune, calibration et analyse des erreurs. |
| **M3 — Active Learning & soutenance** | Boucle de réannotation à partir des feedbacks, explicabilité, synthèses périodiques contrôlées, stabilisation, démonstration et soutenance. |

**Règle d’or :** livrer d’abord un pipeline simple fonctionnel de bout en
bout avant toute optimisation.

## Convention Git

- Une tâche = une branche dédiée, nommée de façon explicite.
- Ouvrir une Pull Request vers la branche d’intégration ; demander une revue
  croisée par un autre membre avant fusion.
- Lier la tâche ou l’issue dans la description de la PR, par exemple
  `Closes #22` lorsque la PR la clôt réellement.
- Garder les changements ciblés et les tests/documents associés dans la même
  PR ; ne jamais commiter de secrets, de données réelles ni de gros poids.

## Déclaration d’usage de l’IA générative

GitHub Copilot est utilisé comme outil d’assistance au développement et à la
documentation. Ses propositions sont relues, vérifiées et comprises par
l’ensemble de l’équipe avant leur intégration. Les décisions métier,
l’annotation et la validation des alertes restent sous contrôle humain.
