# Architecture — Copilote de veille réglementaire CIR/CII

## Objectif et principes

Le système transforme des publications officielles vérifiées en propositions
d’alertes examinables par des consultants. Il ne se substitue ni à la veille
juridique ni à la décision du consultant. Chaque changement, alerte et élément
de synthèse doit conserver une référence vérifiable à la publication, à son
URL, à sa date de publication et au passage exact concerné.

Les URL, interfaces, droits d’accès et modalités de collecte sont décrits dans
`docs/metier_cir_cii.md` et doivent être validés avant activation. Les URL
d’exemple ne désignent aucune source réelle.

## Vue d’ensemble

```text
┌────────────────────────────────┐
│ Sources officielles françaises │
│ BOFiP, Légifrance, agences     │
│ publiques (ex. MESR, Bpifrance)│
└───────────────┬────────────────┘
                │ publications ; URL et date de publication
                v
┌──────────────────────────────┐
│ Collecte & BDD               │
│ src/ingestion/ → SQLite      │
│ documents + document_versions│
└───────────────┬──────────────┘
                │ versions horodatées, contenu et empreinte
                v
┌──────────────────────────────┐
│ Détection & Diff             │
│ src/diff/ → changements      │
│ texte_avant / texte_apres    │
└───────────────┬──────────────┘
                │ changement documenté et traçable
                v
┌──────────────────────────────────────────────────────┐
│ Brique ML — src/ml/                                   │
│ 1. Entités réglementaires + filtrage sémantique       │
│ 2. Criticité : Critique / Important / Bruit           │
│ 3. Routage multi-label vers les profils fictifs      │
│ 4. Explicabilité + préparation Active Learning       │
└────────────────────────┬─────────────────────────────┘
                         │ proposition, scores, raisons
                         v
┌──────────────────────────────────────────┐
│ Alertes, Dashboard & Synthèse sourcée    │
│ alertes ; src/app/ ; src/synthesis/       │
└──────────────────────┬───────────────────┘
                       │ décision explicite du consultant
                       v
┌──────────────────────────────────────────┐
│ Feedback humain                          │
│ Pertinent / Faux positif → feedbacks      │
└──────────────────────┬───────────────────┘
                       │ cas validés/contestés, avec provenance
                       v
┌──────────────────────────────────────────┐
│ Active Learning                          │
│ sélection de cas à réannoter et réévaluer│
└──────────────────────┴───────────────────┘
                       retour contrôlé vers l’entraînement ML
```

Le pipeline ne peut produire un résultat exploitable sans conserver, au
minimum, `source`, `url`, `date_publication`, `texte_avant` et `texte_apres`
dans les objets concernés. Un score faible ou une erreur de traitement ne doit
pas être converti en alerte valide par défaut.

## Frontières des modules et contrats

Les contrats ci-dessous sont les interfaces logiques partagées. Les
implémentations concrètes (formats Python, sérialisation et noms de fonctions)
seront décidées dans les branches dédiées sans modifier leur sens.

| Module | Responsabilités | Entrée contractuelle | Sortie contractuelle |
| --- | --- | --- | --- |
| `src/ingestion/` | Interroger des flux/API autorisés, normaliser les métadonnées, horodater les collectes, dédupliquer et persister les versions. | Configuration locale (sans secret commité) et source explicitement validée ; métadonnées de publication et contenu source. | Document/version avec `source`, `url`, `date_publication`, horodatage de collecte, texte brut/normalisé et empreinte ; erreur de collecte explicite si la source échoue. |
| `src/diff/` | Comparer deux versions d’un même document, détecter les ajouts, suppressions et modifications, éliminer les différences de format sans masquer les changements de fond. | Deux versions persistées et ordonnées, rattachées au même document. | Zéro ou plusieurs changements avec références aux versions, `texte_avant`, `texte_apres`, type de diff et provenance héritée du document. Un document inchangé ne produit pas de changement. |
| `src/ml/` | Extraire entités, filtrer le périmètre, classer la criticité, router et fournir des éléments d’explication. | Objet changement complet et traçable, plus modèles/configurations versionnés. | Proposition structurée : entités extraites, scores/classe, profils candidats et scores, raisons/features, versions des modèles. Le ML ne supprime ni ne réécrit la provenance. |
| `src/synthesis/` | Composer une synthèse périodique à partir de changements/alertes validés et générer les citations associées. | Période, éléments sélectionnés, passages source exacts et métadonnées de provenance. | Synthèse et liste de citations contenant texte exact, `source`, `url`, `date_publication`, et références document/version. Une assertion sans citation vérifiée est omise. |
| `src/app/` | Présenter les alertes et synthèses, afficher les sources, recueillir la décision humaine et exposer l’état de traitement. | Données persistées, résultats ML et synthèses. | Affichage traçable et feedback explicite `Pertinent` ou `Faux positif`, rattaché à l’alerte et au profil ; aucune validation automatique d’une alerte. |

Toute alerte rendue par l’application doit inclure le passage exact cité,
`source`, `url` et `date_publication`. Les trois métadonnées sont obtenues par
jointure du changement vers `documents` ; le passage est conservé dans
`alertes.texte_cite`. La synthèse expose les mêmes champs dans chaque citation.

**Format de date partagé :** stocker les dates sous forme ISO 8601 ; normaliser
les horodatages techniques en UTC. La date de publication doit rester celle
fournie par la source, sans la remplacer par la date de collecte.

**Règle de passage entre modules :** garder les identifiants stables et les
références de provenance ; ne pas transmettre uniquement du texte ou un score
ML. Si une source ne fournit pas une date de publication fiable, signaler la
métadonnée manquante et ne pas la présenter comme vérifiée.

## Modèle relationnel SQLite

Base locale : `data/veille.db`. Activer les clés étrangères à chaque connexion
SQLite (`PRAGMA foreign_keys = ON`). Les types indiqués sont les types SQLite ;
`INTEGER PRIMARY KEY` est l’identifiant entier auto-généré. Utiliser
`TEXT` ISO 8601 pour dates/horodatages, `REAL` pour scores, `INTEGER` (0/1)
pour booléens. Les valeurs `CHECK` proposées font partie du contrat de données.

### Tables et colonnes

#### `documents`

Une ressource officielle suivie, identifiée de manière stable.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `source` | TEXT | Obligatoire ; nom de la source tel que validé dans le référentiel métier. |
| `url` | TEXT | Obligatoire, unique ; URL canonique de la publication. |
| `titre` | TEXT | Titre disponible à la source. |
| `date_publication` | TEXT | Date de publication déclarée par la source ; nullable si absente, jamais inventée. |
| `date_premiere_collecte` | TEXT | Horodatage ISO 8601 UTC de la première collecte. |
| `date_derniere_collecte` | TEXT | Horodatage ISO 8601 UTC de la collecte la plus récente. |
| `actif` | INTEGER | NOT NULL, défaut 1, CHECK 0/1 ; suivi actif ou suspendu. |

#### `document_versions`

Un instantané immuable du contenu collecté d’un document.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `document_id` | INTEGER | NOT NULL, FK vers `documents(id)` ; suppression en cascade uniquement pour données locales dérivées si politique de rétention validée. |
| `numero_version` | INTEGER | NOT NULL, croissant par document ; unique avec `document_id`. |
| `date_collecte` | TEXT | NOT NULL ; horodatage ISO 8601 UTC. |
| `contenu_brut` | TEXT | Texte reçu de la source, conservé pour audit selon les CGU. |
| `contenu_normalise` | TEXT | Texte normalisé exploitable par diff/ML ; conserver le brut si permis. |
| `empreinte_contenu` | TEXT | NOT NULL ; empreinte permettant la déduplication et la détection d’intégrité. |
| `format_source` | TEXT | Format déclaré ou observé (HTML, RSS, JSON, etc.), sans supposer l’URL d’accès. |

Contraintes : `UNIQUE(document_id, numero_version)` et idéalement
`UNIQUE(document_id, empreinte_contenu)`.

#### `changements`

Diff interprétable entre versions d’un même document.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `document_id` | INTEGER | NOT NULL, FK vers `documents(id)`. |
| `version_avant_id` | INTEGER | FK vers `document_versions(id)` ; nullable pour une première version. |
| `version_apres_id` | INTEGER | NOT NULL, FK vers `document_versions(id)`. |
| `texte_avant` | TEXT | Passage exact antérieur ; nullable si ajout. |
| `texte_apres` | TEXT | Passage exact nouveau ; nullable si suppression. |
| `type_changement` | TEXT | NOT NULL ; valeur contrôlée, par exemple `ajout`, `modification`, `suppression`. |
| `date_detection` | TEXT | NOT NULL ; horodatage ISO 8601 UTC. |
| `empreinte_diff` | TEXT | NOT NULL ; déduplication des changements équivalents. |

Contraintes : versions avant/après rattachées au `document_id` indiqué ;
`UNIQUE(document_id, empreinte_diff)`. Le document fournit `source`, `url` et
`date_publication` à joindre au changement ; les systèmes en aval les gardent
dans leur représentation.

#### `consultants`

Référentiel de profils de routage fictifs ; aucune identité de consultant réel.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `code_profil` | TEXT | NOT NULL, UNIQUE ; l’un de `CIR_IT_IA`, `CIR_BIOTECH_SANTE`, `CII_PME`, `CONTROLE_FISCAL`. |
| `libelle` | TEXT | NOT NULL ; nom lisible du profil fictif. |
| `description` | TEXT | Description anonymisée des domaines de veille. |
| `pole` | TEXT | NOT NULL ; pôle métier fictif du profil. |
| `mots_cles_prioritaires_json` | TEXT | NOT NULL ; liste JSON de mots-clés prioritaires. |
| `sources_preferees_json` | TEXT | NOT NULL ; liste JSON limitée à `BOFIP`, `LEGIFRANCE`, `AGENCE`. |
| `seuil_criticite_min` | TEXT | NOT NULL, CHECK parmi `Important`, `Critique`. |
| `actif` | INTEGER | NOT NULL, défaut 1, CHECK 0/1. |

Dans `data/consultants.json`, `consultant_id` correspond à `code_profil`,
`nom_fictif` à `libelle` et `description_metier` à `description`. Les listes
`mots_cles_prioritaires` et `sources_preferees` sont sérialisées en JSON dans
les colonnes suffixées `_json` afin de conserver les métadonnées de routage.

#### `alertes`

Proposition de routage d’un changement vers un profil, en attente de décision
humaine.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `changement_id` | INTEGER | NOT NULL, FK vers `changements(id)`. |
| `consultant_id` | INTEGER | NOT NULL, FK vers `consultants(id)` ; profil fictif destinataire. |
| `classe_criticite` | TEXT | NOT NULL, CHECK parmi `Critique`, `Important`, `Bruit`. |
| `score_criticite` | REAL | Score de modèle, nullable avant classification ; conserver la convention/version du modèle ailleurs dans les métadonnées du résultat. |
| `score_routage` | REAL | Score d’adéquation au profil, nullable avant routage. |
| `texte_cite` | TEXT | NOT NULL ; passage exact de la version source justifiant l’alerte, vérifié comme sous-chaîne de cette version. |
| `explication` | TEXT | Justification/features associées à la proposition ; ne remplace pas la source. |
| `statut` | TEXT | NOT NULL, défaut `A_TRAITER`, CHECK parmi `A_TRAITER`, `PERTINENT`, `FAUX_POSITIF`, `TRAITEE`. |
| `date_creation` | TEXT | NOT NULL ; horodatage ISO 8601 UTC. |
| `date_decision` | TEXT | Nullable ; date de décision humaine. |

Contrainte : `UNIQUE(changement_id, consultant_id)` pour éviter de multiplier
les alertes identiques au même profil.

#### `feedbacks`

Journal append-only des décisions et annotations humaines, pseudonymisées.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `alerte_id` | INTEGER | NOT NULL, FK vers `alertes(id)`. |
| `consultant_id` | INTEGER | NOT NULL, FK vers `consultants(id)` ; profil concerné, sans nom de personne. |
| `decision` | TEXT | NOT NULL, CHECK parmi `Pertinent`, `Faux positif`. |
| `commentaire_anonymise` | TEXT | Nullable ; justification sans donnée personnelle ou client. |
| `date_feedback` | TEXT | NOT NULL ; horodatage ISO 8601 UTC. |
| `version_modele` | TEXT | Nullable ; version du modèle ayant produit la proposition évaluée. |

Chaque correction crée une nouvelle ligne ; ne pas écraser l’historique des
décisions. Une seule alerte ne peut être annotée qu’avec un feedback correspondant
au même profil.

#### `syntheses`

Synthèse périodique et références de citation associées.

| Colonne | Type | Contraintes / sens |
| --- | --- | --- |
| `id` | INTEGER | Clé primaire. |
| `periode_debut` | TEXT | NOT NULL ; début inclus de la période, ISO 8601. |
| `periode_fin` | TEXT | NOT NULL ; fin incluse de la période, ISO 8601. |
| `date_generation` | TEXT | NOT NULL ; horodatage ISO 8601 UTC. |
| `contenu` | TEXT | NOT NULL ; texte de la synthèse. |
| `citations_json` | TEXT | NOT NULL ; citations avec `changement_id`, `alerte_ids`, `consultants_cibles`, `criticite`, `document_id`, `version_id`, `titre`, `source`, `url`, `date_publication` et `texte_cite`. |
| `statut_validation` | TEXT | NOT NULL, défaut `BROUILLON`, CHECK parmi `BROUILLON`, `A_VALIDER`, `VALIDEE`, `REJETEE`. |
| `version_generateur` | TEXT | Nullable ; version du code/modèle ayant produit le brouillon. |

La période est inclusive : `date_debut <= date_publication <= date_fin`.
Le texte exact de chaque citation (`texte_cite`) doit être une sous-chaîne de la version
indiquée. La relation aux documents/versions portée par `citations_json` est
validée par l’application à la lecture/écriture ; ces identifiants JSON ne sont
pas des clés étrangères SQLite.

### Relations et index

```text
documents 1 ── N document_versions
documents 1 ── N changements
document_versions 1 ── N changements (version_avant / version_apres)
changements 1 ── N alertes
consultants 1 ── N alertes
alertes 1 ── N feedbacks
consultants 1 ── N feedbacks
syntheses ── citations_json ── documents / document_versions
```

Créer au minimum des index sur `document_versions(document_id, numero_version)`,
`changements(document_id, date_detection)`, `alertes(statut, date_creation)`,
`alertes(consultant_id, statut)` et `feedbacks(alerte_id, date_feedback)`.
Les opérations de persistance qui créent une version, un changement ou une
alerte doivent être transactionnelles et idempotentes.

## Détail de la brique ML

Les résultats des sous-modules ML sont des propositions accompagnées de leurs
scores et explications. Le modèle ne constitue pas une source réglementaire.
Chaque prédiction conserve les identifiants du changement, du document et de la
version source, ainsi que la version du modèle et les paramètres utiles à sa
reproduction.

### 1. Entités et filtrage sémantique

- Extraire les entités réglementaires utiles : taux, plafonds, dates, numéros
  et références d’articles du CGI. Conserver pour chaque entité le passage
  d’origine et, si disponible, ses offsets dans `texte_apres`.
- Distinguer une valeur extraite d’une interprétation : la valeur doit être
  retrouvable dans le passage source ; toute normalisation garde le texte brut.
- Filtrer le périmètre CIR/CII par similarité sémantique, en évaluant des
  embeddings multilingues ou adaptés au français. La similarité sert au
  classement/filtrage, pas à prouver un fait juridique.
- Documenter le modèle d’embedding, les seuils, les jeux de validation et les
  faux négatifs observés. Un document sans preuve textuelle traçable n’est pas
  transformé en fait réglementaire.

### 2. Classification de criticité

Étiquettes métier : `Critique`, `Important`, `Bruit`. Comparer sur le même jeu
de données et les mêmes partitions :

- **Baseline :** TF-IDF + Logistic Regression ; évaluer également XGBoost selon
  la qualité des variables disponibles.
- **Modèle avancé :** CamemBERT fine-tuné, avec stratégie explicite de gestion
  du déséquilibre des classes (pondération, échantillonnage ou méthode justifiée).
- Calibrer les probabilités et les seuils selon le compromis Précision/Rappel
  convenu avec l’équipe métier. Publier les seuils, la calibration et les
  erreurs associées ; ne pas optimiser un score global au détriment de la
  détection des changements importants.
- Garder les cas incertains pour revue humaine plutôt que de leur attribuer
  silencieusement une classe certaine.

### 3. Routage multi-label et matching sémantique

Attribuer zéro, un ou plusieurs profils fictifs à une alerte candidate :

- `CIR_IT_IA`
- `CIR_BIOTECH_SANTE`
- `CII_PME`
- `CONTROLE_FISCAL`

Comparer une méthode multi-label supervisée et un matching sémantique sur des
descriptions de profils anonymisées. Enregistrer les profils candidats, leurs
scores et le seuil de décision. Le routage ne crée pas d’identité réelle et ne
doit pas éliminer l’accès à une alerte par le consultant chargé de sa revue.

### 4. Explicabilité et Active Learning

- Pour les modèles linéaires, exposer les poids/features contribuant au score ;
  pour les modèles compatibles, évaluer SHAP. Les explications sont des
  indices du modèle, pas des justifications juridiques.
- Présenter le passage source exact à côté de l’explication.
- Alimenter l’Active Learning avec les décisions `Pertinent` / `Faux positif`,
  en privilégiant les cas incertains, les désaccords et les classes rares.
- Contrôler la qualité des labels, séparer les partitions d’évaluation de
  l’entraînement et conserver la traçabilité des versions de dataset/modèle.
  Un feedback ne devient pas vérité terrain sans contrôle de cohérence.

## Protocole d’évaluation scientifique commun

1. Définir un guide d’annotation partagé et annoter une partie du corpus par
   au moins deux annotateurs ; calculer le **Kappa de Cohen** et résoudre les
   ambiguïtés du guide avant de figer les labels.
2. Séparer les données d’entraînement, de validation et de test sans fuite
   entre versions d’un même document. Fixer `random_state=42` lorsque le
   composant le permet et consigner les partitions.
3. Comparer chaque modèle avancé à la baseline sur les mêmes données.
4. Rapporter **Précision, Rappel, F1-score macro et pondéré**, **matrice de
   confusion** et **courbe Précision-Rappel** ; expliciter la classe positive
   et le seuil utilisé. Pour le routage multi-label, publier les métriques par
   profil ainsi que la moyenne adaptée.
5. Enregistrer paramètres, versions et résultats reproductibles dans
   `reports/` ; analyser les erreurs et les seuils avec les responsables
   métier. Ne pas enregistrer de données client dans les rapports.

## Sécurité, conformité, erreurs et anti-hallucination

- **Conformité des sources :** privilégier les interfaces officielles, flux
  RSS et données ouvertes après vérification des CGU. Respecter les quotas,
  temporisations et conditions d’accès ; aucun contournement, collecte
  agressive ou accès non autorisé. Suspendre une source si ses conditions ou
  son URL ne sont pas confirmées.
- **Secrets :** lire les clés depuis l’environnement (`python-dotenv` en
  développement local), garder `.env` hors Git, ne jamais écrire les secrets
  dans les journaux, rapports, erreurs ou exemples.
- **Données :** utiliser exclusivement des données fictives ou anonymisées ;
  limiter l’accès à la base locale et définir une politique de rétention
  compatible avec les droits des sources.
- **Provenance :** rendre obligatoires `source`, `url`, `date_publication` et
  `texte_apres` pour un changement exploitable ; pour une modification,
  conserver aussi `texte_avant`. Une date absente reste absente et est signalée.
- **Erreurs :** distinguer erreur réseau, réponse invalide, parsing, base,
  modèle et génération. Journaliser le contexte technique non sensible et
  l’identifiant concerné ; remonter un état d’échec explicite, sans fabriquer
  un document, une prédiction ou une synthèse de succès. Réessayer uniquement
  selon une politique bornée et compatible avec les CGU.
- **Anti-hallucination :** construire les synthèses uniquement à partir des
  passages persistés ; associer chaque assertion à une citation exacte avec
  source, URL et date. Valider que l’extrait est contenu dans la version
  citée. Omettre toute assertion non étayée et bloquer la publication d’une
  synthèse dont les citations obligatoires manquent. La relecture humaine
  reste requise.

## Plan d’intégration incrémental

- **M1 — MVP bout-en-bout :** valider un petit périmètre de sources et les
  modalités d’accès ; enregistrer documents/versions ; produire un diff ;
  faire passer un changement dans une baseline simple ; afficher une alerte
  sourcée et enregistrer la décision humaine. La synthèse peut rester
  déterministe et fondée sur des extraits.
- **M2 — ML avancé & mi-parcours :** stabiliser guide et dataset ; livrer les
  quatre sous-modules ML par incréments ; comparer les modèles à la baseline ;
  intégrer calibration, routage, métriques et explications au tableau de bord.
- **M3 — Active Learning & soutenance :** utiliser les feedbacks contrôlés
  pour sélectionner les cas à réannoter ; réévaluer sans fuite de données ;
  compléter les synthèses périodiques, la traçabilité, les tests et la
  démonstration finale.

**Règle d’or : un pipeline simple fonctionnel de bout en bout avant toute
optimisation.**
