# Entraînement CamemBERT dans Kaggle

Ce script est une expérience facultative de comparaison avec la baseline
TF-IDF. Il utilise exclusivement un CSV conforme au [guide
d’annotation](annotation_guide.md), composé de données fictives ou anonymisées.
Ne pas charger de données client dans Kaggle ni dans un autre environnement
externe.

## Préparer l’expérience

1. Préparer un CSV annoté selon l’en-tête du guide et contrôler manuellement
   les labels. Préserver les textes et les classes d’origine.
2. Importer le dépôt dans un notebook Kaggle autorisé par l’équipe, puis
   fournir le chemin du CSV et un répertoire de sortie inscriptible.
3. Activer Internet uniquement si le téléchargement du tokenizer et du modèle
   pré-entraîné est permis par les règles Kaggle et les conditions applicables.
   Sinon, fournir localement les poids déjà disponibles.
4. Figer les partitions avant l’expérience et ne comparer à une baseline que
   si elle est évaluée sur les mêmes lignes du jeu de test.

## Exécution

```bash
python -m src.ml.camembert_kaggle \
  --input chemin/annotations.csv \
  --output-dir reports \
  --model-dir models/camembert \
  --seed 42 \
  --max-fpr 0.05 \
  --baseline-metrics reports/metrics_tfidf_logreg.json
```

Le module n’importe ni PyTorch ni Transformers tant que l’entraînement n’est
pas demandé. Le CSV est séparé de manière stratifiée en trois partitions
disjointes : `train`, `validation` et `test`. Chaque partition contient les
trois classes ; il faut au minimum trois exemples par classe. En dessous de ce
minimum, le script échoue explicitement au lieu de publier des métriques
trompeuses sur un petit corpus.

À chaque époque, le checkpoint est sélectionné selon le F1 macro de
validation. Après sélection, le seuil `Critique` est calibré uniquement sur
les labels et probabilités de validation : parmi les seuils dont le taux de
faux positifs respecte `--max-fpr`, le script retient celui qui maximise le
rappel. Ce seuil figé est ensuite appliqué au jeu `test`, qui n’intervient ni
dans l’entraînement, ni dans la sélection du checkpoint, ni dans la
calibration. Seules les prédictions finales sur `test` alimentent les
métriques, la matrice de confusion et la courbe Précision-Rappel.

Le JSON `metrics_camembert.json` contient `threshold_val`, les métriques
finales sous `test_metrics`, la graine, les tailles de partition et les indices
de lignes (`split_indices`) afin de rendre l’expérience vérifiable. Le seuil
n’est pas une décision métier ; examiner les erreurs avec l’équipe.

Les métriques et figures sont écrites dans `--output-dir`. Les poids,
tokenizer et paramètres de calibration restent dans `--model-dir`, qui ne doit
pas être ajouté à Git. Les petits corpus fictifs ne permettent pas de conclure
à une performance industrielle.
