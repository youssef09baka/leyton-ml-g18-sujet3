# Instructions Copilot — Groupe G18

- Rédiger la documentation, les docstrings et les commentaires techniques en
  français. Garder des noms de code propres et cohérents ; tout code Python
  doit inclure des type hints.
- Respecter les CGU : ne jamais implémenter de scraping agressif. Préserver la
  provenance de bout en bout (`source`, `url`, `date_publication`,
  `texte_avant`, `texte_apres`) et ne jamais inventer une source ou une URL.
- Pour tout modèle, comparer les résultats à une baseline, fixer
  `random_state=42` lorsque disponible et enregistrer les métriques dans
  `reports/`. Ne jamais commiter de poids volumineux.
- Respecter les frontières des dossiers `src/` et les contrats de
  `docs/architecture.md`. Ajouter des tests unitaires `pytest` pour chaque
  module métier.
- Charger les secrets depuis l’environnement avec `python-dotenv` ; ne jamais
  hardcoder, afficher ou journaliser de clé API.
- Les données utilisées sont fictives ou anonymisées. L’IA propose ; le
  consultant prend la décision. Chaque alerte et synthèse reste strictement
  sourcée et vérifiable.
