# Copilote de Veille Réglementaire CIR/CII — ESISA x Leyton CognitX (Groupe G18)

**Dépôt :** `leyton-ml-g18-sujet3`  
**Échéance finale :** 25 janvier 2027  
**Cadre :** Projet industriel ESISA x Leyton CognitX — Sujet 3

---

## 1. Contexte et problème métier

Les dispositifs fiscaux français **CIR** (Crédit d'Impôt Recherche) et **CII** (Crédit d'Impôt Innovation) reposent sur un socle réglementaire mouvant : mises à jour doctrinales du **BOFIP**, modifications du Code Général des Impôts via **Légifrance**, et publications d'agences publiques (**Bpifrance**, **MESR**).

Pour les consultants en financement de l'innovation, la veille manuelle présente trois risques majeurs :
1. **Le bruit informationnel** : corrections typographiques, reformulations sans portée fiscale ou textes hors périmètre.
2. **Le risque de manquement** : rater un changement de taux, de plafond, de date d'application ou d'éligibilité.
3. **La perte de temps** : synthétiser et diffuser manuellement la bonne information au bon spécialiste métier.

**Objectif du projet :** concevoir un copilote de veille réglementaire de bout en bout capable de :
- Collecter en continu les sources officielles françaises dans le strict respect des CGU.
- Détecter automatiquement les changements réels entre versions de textes.
- Filtrer le bruit et classifier la criticité (`Critique`, `Important`, `Bruit`) par Machine Learning.
- Router chaque alerte pertinente vers les bons profils de consultants fictifs.
- Générer une synthèse périodique **strictement sourcée** (texte exact, URL, date de publication).
- Intégrer un **humain dans la boucle** (`Pertinent` / `Faux positif`) pour alimenter une boucle d'Active Learning.

---

## 2. Équipe G18 et répartition des rôles

Tous les membres du groupe contribuent activement à la fois à l'ingénierie logicielle et à la chaîne Machine Learning.

| Membre | Rôle principal | Responsabilités Ingénierie & ML |
| :--- | :--- | :--- |
| **Makhoukh Youssef** | Chef de projet & Architecte ML | Architecture globale, intégration bout-en-bout, protocole d'évaluation ML, explicabilité (SHAP / poids de features) et boucle d'Active Learning. |
| **Mouad Bouhlal** | Data & NLP Engineer | Collecte conforme CGU (API officielles, RSS, Open Data), moteur de diff technique, prétraitement NLP et filtrage par similarité sémantique (embeddings). |
| **Nada Guennoun** | ML Scientist (Criticité) | Guide d'annotation, constitution du dataset collectif, modèles de classification de criticité (Baseline TF-IDF + LogReg/XGBoost vs CamemBERT) et calibration des seuils. |
| **Asmae Ouedghiri** | ML Engineer & Produit | Modèle de routage multi-label / matching sémantique, génération de synthèses périodiques sourcées et tableau de bord interactif Streamlit. |

---

## 3. Arborescence du dépôt

```text
leyton-ml-g18-sujet3/
├── .github/
│   └── copilot-instructions.md   # Règles persistantes pour GitHub Copilot
├── data/
│   ├── raw/                      # Données brutes collectées (non versionnées si volumineuses)
│   ├── processed/                # Jeux de données nettoyés, annotés et features
│   └── veille.db                 # Base SQLite locale (générée à l'exécution, ignorée par Git)
├── docs/
│   ├── architecture.md           # Architecture technique, contrats d'interface et schéma SQLite
│   └── metier_cir_cii.md         # Référentiel métier CIR/CII et URLs officielles vérifiées
├── reports/                      # Métriques d'évaluation, matrices de confusion, synthèses générées
├── src/
│   ├── ingestion/                # Collecte conforme CGU (API PISTE/Légifrance, RSS BOFIP, Open Data)
│   ├── diff/                     # Détection de changements et calcul de diff texte avant/après
│   ├── ml/                       # Entités, embeddings, criticité, routage, SHAP & Active Learning
│   ├── synthesis/                # Génération de synthèses périodiques strictement sourcées
│   └── app/                      # Tableau de bord Streamlit et interface de feedback humain
├── .env.example                  # Modèle de variables d'environnement (sans secrets)
├── requirements.txt              # Dépendances Python du projet
└── README.md                     # Documentation principale du dépôt