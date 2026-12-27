# Guide d’annotation des changements CIR/CII

## Objectif et principes

Ce guide harmonise l’annotation des changements détectés dans des publications
de veille CIR/CII. Les annotateurs évaluent l’effet potentiel du changement,
pas la qualité rédactionnelle de la source ni une hypothétique décision
juridique. Les exemples ci-dessous sont **fictifs / illustratifs** : ils ne
décrivent aucune règle, aucun taux ni aucun délai réel.

Chaque annotation doit pouvoir être relue à partir de `source`,
`date_publication`, `texte_avant` et `texte_apres`. Ne pas compléter une
information absente par supposition. Décrire l’incertitude dans `commentaire`
et demander un arbitrage si le texte ne permet pas de conclure.

## Classes de criticité

| Classe | Définition opérationnelle | Critères discriminants |
| --- | --- | --- |
| `Critique` | Changement susceptible de modifier directement une condition d’éligibilité, une obligation déterminante ou une échéance dont le non-respect peut faire perdre un droit ou créer un risque important. | Un critère de fond, un délai d’effet/dépôt ou une obligation est ajouté, supprimé ou modifié ; l’effet potentiel est direct et important. Un taux ou plafond ne peut être qualifié ainsi que si sa modification est effectivement présente dans le texte fourni et vérifiable. |
| `Important` | Information de fond ou précision opérationnelle susceptible de modifier la préparation d’un dossier, sa justification ou son traitement, sans changement clairement établi d’un critère majeur ou d’une échéance déterminante. | Mise à jour d’une notice, d’un formulaire, des pièces à fournir, d’une modalité de justification ou d’une interprétation administrative nécessitant une revue par le bon profil. |
| `Bruit` | Différence sans effet identifiable sur les droits, obligations, délais, justificatifs ou pratiques métier. | Coquille, typographie, mise en page, renumérotation purement cosmétique ou reformulation dont le sens reste strictement identique. |

### Arbre de décision rapide

```text
Le texte avant/après est-il disponible et la différence vérifiable ?
  ├─ Non → annoter provisoirement « Important », décrire l’incertitude
  │        et demander un arbitrage ; ne pas inférer le contenu manquant.
  └─ Oui
      ├─ La différence change-t-elle un critère d’éligibilité,
      │  une obligation majeure ou une échéance déterminante ?
      │    ├─ Oui → Critique
      │    └─ Non
      ├─ Change-t-elle une modalité de dossier, de preuve ou de traitement ?
      │    ├─ Oui → Important
      │    └─ Non
      └─ Est-elle strictement éditoriale, sans effet métier ? → Bruit
```

### Cas limites

- **Changement de date d’effet :** `Critique` si la date modifie réellement
  l’entrée en vigueur ou le délai applicable et peut changer une décision ou
  une action à mener ; `Important` si elle précise un calendrier sans effet
  déterminant démontré. Comparer les passages exacts et le contexte.
- **Suppression d’un paragraphe :** annoter selon le contenu supprimé. La
  suppression d’une condition ou d’une obligation peut être `Critique` ; celle
  d’une modalité de justification est généralement `Important`. Si le passage
  supprimé est introuvable ou son effet indéterminé, noter l’incertitude et
  arbitrer plutôt que conclure à `Bruit`.
- **Simple mise en forme :** `Bruit` si aucun mot, chiffre, renvoi ou sens
  n’est modifié. Une renumérotation qui casse un renvoi ou change la référence
  utilisée dans un dossier n’est pas automatiquement cosmétique.
- **Chiffre, taux ou plafond :** ne jamais en déduire la valeur à partir d’une
  source extérieure ou de sa mémoire. Vérifier que les deux valeurs figurent
  dans les extraits. Si leur portée est ambiguë, noter le doute et arbitrer.
- **Plusieurs effets dans un même diff :** évaluer le changement le plus
  impactant et expliquer les autres effets dans `commentaire`. Ne pas diluer
  un impact critique en plusieurs labels moins élevés.
- **Information insuffisante :** utiliser `Important` comme classement
  provisoire prudent, renseigner les éléments manquants dans `commentaire` et
  soumettre le cas à arbitrage. Cette règle ne transforme pas l’incertitude en
  conclusion juridique.

## Routage multi-label

Une alerte `Critique` ou `Important` peut cibler de **1 à 4 profils**. Choisir
chaque profil dont le domaine est directement concerné par le passage modifié ;
ne pas router par défaut vers tous les profils. Une alerte `Bruit` ne cible
aucun profil : laisser `consultants_cibles` vide.

| Code du profil | Cibler lorsque le changement concerne notamment… |
| --- | --- |
| `CIR_IT_IA` | Les activités de recherche en informatique, logiciels, données, intelligence artificielle ou ingénierie numérique. |
| `CIR_BIOTECH_SANTE` | Les travaux de recherche en biotechnologies, sciences du vivant, santé ou domaines expérimentaux associés. |
| `CII_PME` | Les activités d’innovation de produit, prototype ou conception relevant du périmètre CII des PME, sans présumer d’une éligibilité réelle. |
| `CONTROLE_FISCAL` | Les justificatifs, demandes d’information, contrôles, procédures, rescrits ou conséquences de conformité fiscale. |

Plusieurs profils peuvent être sélectionnés si le texte a des conséquences
distinctes pour chacun. Dans le CSV, séparer les codes par un point-virgule
(`;`), sans espaces ; conserver l’ordre du tableau ci-dessus. Pour `Bruit`,
utiliser une cellule vide, pas un libellé « aucun ».

## Exemples d’annotation

Les six exemples sont **fictifs / illustratifs**. Les formulations et
conséquences sont des scénarios d’entraînement et ne décrivent pas le droit
français en vigueur.

### `Critique`

1. **Condition simulée :** un texte fictif ajoute une condition de preuve
   technique à une catégorie d’opérations auparavant couverte sans cette
   condition. Classer `Critique` si la différence exacte est établie ; router
   vers le ou les profils correspondant aux opérations concernées.
2. **Échéance simulée :** une version fictive remplace une date limite par une
   autre date, explicitement marquée comme illustrative, susceptible de
   modifier le calendrier d’action. Classer `Critique` si l’effet sur les
   dossiers est direct ; ne pas reprendre ces dates comme délais réels.

### `Important`

1. **Notice fictive :** une notice illustrative précise qu’un justificatif
   doit désormais expliciter le lien entre les travaux décrits et les
   dépenses déclarées, sans modifier le critère d’éligibilité lui-même.
   Classer `Important`.
2. **Formulaire fictif :** un formulaire illustratif ajoute un champ de
   description de prototype et une consigne de remplissage. Classer
   `Important` et router vers `CII_PME` si ce champ concerne ce profil.

### `Bruit`

1. **Coquille fictive :** une faute typographique est corrigée dans une phrase,
   sans modification d’un terme métier ni du sens. Classer `Bruit` et ne
   sélectionner aucun profil.
2. **Mise en page fictive :** un titre est déplacé et l’espacement d’une liste
   change, tandis que le texte, l’ordre logique et les renvois restent
   identiques. Classer `Bruit` et ne sélectionner aucun profil.

## Protocole d’annotation collective

### Répartition

Les quatre membres — Youssef, Mouad, Nada et Asmae — reçoivent des lots de
taille aussi équilibrée que possible. Le générateur inclut dans chaque lot le
même échantillon commun, par défaut 20 % des diffs ; le reste est distribué
équitablement. Chaque membre annote son fichier sans consulter les réponses
des autres sur l’échantillon commun. Garder le même `diff_id` pour une même
ligne dans les quatre lots.

Avant l’annotation, relire ensemble les définitions et répondre aux questions
de calibration sur quelques cas d’essai hors échantillon commun. Pendant
l’annotation indépendante, ne pas modifier la classe ou le routage d’un autre
annotateur.

### Mesure d’accord et arbitrage

1. Comparer les quatre annotations du lot commun après leur remise. Calculer
   le Kappa de Cohen pour la criticité, en comparant les six paires
   d’annotateurs ; rapporter les valeurs par paire et leur moyenne. Pour le
   routage multi-label, calculer également des accords binaires par profil.
2. La cible de calibration est une moyenne des Kappa de Cohen **supérieure ou
   égale à 0,70** pour la criticité. Examiner aussi les désaccords par classe
   et par profil ; une moyenne ne masque pas un désaccord récurrent.
3. Si la cible n’est pas atteinte, reprendre les cas divergents, préciser le
   guide et annoter un nouvel échantillon commun avant de figer le jeu de
   référence. Ne pas supprimer les annotations originales.
4. Pour chaque désaccord, chaque annotateur indique le passage et le critère
   appliqué. Une séance d’arbitrage collective confronte les preuves textuelles
   au guide ; Nada coordonne la consolidation du label, et Youssef consigne la
   décision et le motif dans le commentaire d’arbitrage.
5. Si le texte source ne permet pas de trancher, conserver le doute et demander
   une validation métier ; ne pas inventer de règle. Les labels arbitrés sont
   conservés séparément des réponses individuelles afin de préserver la
   traçabilité.

## Format du CSV d’annotation

L’en-tête, dans cet ordre, est exactement :

```text
diff_id,source,date_publication,texte_avant,texte_apres,criticite,consultants_cibles,commentaire,annotateur
```

| Colonne | Contenu attendu |
| --- | --- |
| `diff_id` | Identifiant stable de la différence ; identique dans les quatre lots pour un même diff. |
| `source` | Source déclarée, sans en déduire une URL ou une autorité non vérifiée. |
| `date_publication` | Date fournie avec le changement ; vide si elle est absente. |
| `texte_avant` | Extrait exact antérieur ; vide si le changement est un ajout. |
| `texte_apres` | Extrait exact après changement ; vide si le changement est une suppression. |
| `criticite` | Une valeur parmi `Critique`, `Important`, `Bruit`. |
| `consultants_cibles` | Codes de profils séparés par `;` ; cellule vide pour `Bruit`. |
| `commentaire` | Justification courte, référence au passage pertinent ou incertitude/arbitrage. |
| `annotateur` | Identifiant convenu de l’annotateur : `youssef`, `mouad`, `nada` ou `asmae`. |

Utiliser l’encodage UTF-8 et conserver le contenu textuel source sans
reformulation dans `texte_avant` et `texte_apres`.
Un lot exporté par l’outil d’Active Learning laisse `annotateur` vide par
défaut : il doit être assigné avant l’annotation. Le champ peut être
prérempli avec l’identifiant convenu lorsque le lot est attribué à l’avance.
