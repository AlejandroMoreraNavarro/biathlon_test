# Projet biathlon : stratégie de course pour Alvar Åkerman (ATH426)

Test technique pour un staff de performance en biathlon. L'objectif est de construire une stratégie pour Alvar Åkerman, 13e du classement général avec 936 points, à 38 points du top 10.

La semaine finale comprend quatre courses au Col des Aiguilles (1 610 m) :

- R37 : Individuelle 20 km
- R38 : Sprint 10 km
- R39 : Poursuite 12,5 km
- R40 : Mass Start 15 km

L'objectif proposé est de terminer la saison dans le top 10 du classement général. Compte tenu de la situation initiale, le projet cherche également à identifier des leviers concrets permettant d'améliorer les performances et les points marqués, même si cet objectif n'est pas atteint.

## 1. Approche

Le projet repose sur quatre scripts principaux qui analysent les données historiques, modélisent les performances et recherchent une stratégie de course.

L'optimisation porte principalement sur deux leviers :

- **L'allure de ski** : variation de la vitesse sur différentes portions de la boucle.
- **Le temps d'installation au tir** : temps consacré à la préparation avant la première balle.

L'objectif du simulateur est de minimiser le temps de course attendu, sous une contrainte de fréquence cardiaque.

**Résultat principal :** les simulations prédisent des gains de 31 à 61 secondes selon le format. Ils proviennent principalement de l'augmentation de l'allure. Les résultats restent théoriques et les stratégies optimales se situent aux limites de la grille testée.

## 2. Données

Les principales sources utilisées sont :

| Fichier | Contenu |
|---|---|
| `races.csv` | Formats, étapes, distances et conditions météorologiques |
| `results.csv` | Résultats, temps et fautes par passage |
| `athletes.csv` | Caractéristiques des athlètes et données physiologiques |
| `shots.csv` | Résultats détaillés de chaque balle |
| `timeseries/R*.parquet` | Séries temporelles à 1 Hz : vitesse GPS, fréquence cardiaque et secteur |

Les données couvrent les 36 courses de la saison régulière et l'ensemble des athlètes disponibles.

Quelques chiffres :
- 5 689 boucles de ski initialement extraites.
- 5 575 boucles conservées après filtrage.
- 6 440 passages au tir.
- Åkerman a participé à 9 individuelles, 9 sprints, 9 poursuites et 8 Mass Starts.

Les courses de la semaine finale ne disposent pas de données réelles : les simulations utilisent les prévisions météorologiques et les caractéristiques des parcours fournies.

## 3. Reproduire le projet

Toutes les commandes sont à lancer depuis la racine du dépôt.

```bash
pip install -r requirements.txt

python scripts/donnees_par_shot.py
python scripts/hr_dynamic.py
python scripts/modele_tir.py
python scripts/modele_course.py
python scripts/optim_course.py
python scripts/rapport_strategie.py
```

Les scripts sont exécutés dans cet ordre car certains utilisent les fichiers générés par les précédents.

### Principaux fichiers générés

| Fichier | Description |
|---|---|
| `shots_features.parquet` | Données enrichies pour l'analyse du tir |
| `loops2.parquet` | Données agrégées par boucle de ski |
| `modele_tir.json` | Paramètres du modèle de probabilité de réussite |
| `optim_course_results.csv` | Résultats de l'optimisation |
| `optim_course_sensitivity.csv` | Analyse de sensibilité |
| `rapport_strategie.txt` | Synthèse textuelle des recommandations |

Les scripts utilisent des graines fixes pour les parties comportant de l'aléatoire.

## 4. Description des scripts

### `donnees_par_shot.py` — Préparation des données de tir

Construit une table contenant une ligne par balle tirée.

Les variables ajoutées comprennent notamment :
- Le temps d'installation avant la première balle.
- La fréquence cardiaque moyenne des 10 secondes précédant l'arrivée au pas de tir, rapportée à la FC maximale.
- Les informations relatives à l'athlète, à la course et au passage.

**Sortie :** `shots_features.parquet`.

### `hr_dynamic.py` — Dynamique cardiaque

Étudie la relation entre la vitesse de ski et la fréquence cardiaque à la fin d'une boucle.

L'effort est décomposé en plusieurs fenêtres temporelles afin d'identifier les périodes les plus associées à la FC d'entrée au tir.

Deux spécifications sont comparées :
- **Spec A :** effets fixes course × boucle et athlète.
- **Spec B :** centrage des variables au niveau athlète × course et effets fixes course × boucle.

**Sortie :** `loops2.parquet` et rapport de régression.

### `modele_tir.py` — Probabilité de réussite au tir

Construit une régression logistique pour estimer la probabilité de toucher une cible.

Les principales variables explicatives sont :
- L'athlète.
- La position de tir.
- Le numéro du passage.
- Le format de course.
- Le vent à la station.
- Le temps d'installation.
- La fréquence cardiaque avant l'arrivée au pas de tir.

Le modèle est évalué hors échantillon, en utilisant les étapes 1 à 7 pour l'entraînement et les étapes 8 et suivantes pour le test. Il est comparé à un modèle de référence utilisant uniquement l'identité de l'athlète.

**Sortie :** `modele_tir.json`, contenant les paramètres nécessaires aux prédictions.

### `modele_course.py` — Simulation des performances

Combine plusieurs briques :
1. Modèle du temps de ski par athlète et format.
2. Estimation des temps passés au pas de tir.
3. Modélisation de la relation entre vitesse et fréquence cardiaque.
4. Prédiction des fautes à partir du modèle de tir.
5. Estimation du temps total de course.

Le simulateur permet de modifier l'allure et le temps d'installation afin d'estimer leurs conséquences sur le temps final et le nombre de fautes.

Il intègre également une composante de variabilité des performances pour les simulations Monte-Carlo.

**Sortie :** rapport de validation et fonctions de simulation utilisées par l'optimiseur.

### `optim_course.py` — Optimisation de la stratégie

Recherche la combinaison d'allure et de temps d'installation qui minimise le temps de course attendu.

Les variables testées sont :
- `x0`, `x1`, `x2` : variations de vitesse sur les différentes fenêtres de la boucle.
- `ds` : variation du temps d'installation par passage.

Une grille de 875 stratégies est évaluée pour chaque format et chaque spécification cardiaque.

L'optimisation est réalisée sous une contrainte de fréquence cardiaque moyenne de ski, définie à partir du P95 historique d'Åkerman.

**Sorties :**
- `optim_course_results.csv`
- `optim_course_sensitivity.csv`

### `rapport_strategie.py` — Synthèse des recommandations

Traduit les résultats de l'optimisation en recommandations lisibles.

Pour chaque format, le rapport présente notamment :
- Les gains de temps prédits.
- L'évolution attendue des fautes.
- L'effet des variations d'allure et du temps d'installation.
- La comparaison entre les spécifications A et B.

**Sortie :** `rapport_strategie.txt`.

## 5. Résultats de l'optimisation

Les résultats suivants correspondent aux stratégies optimales trouvées avec la grille initiale.

| Course | Gain prédit (Spec A) | Variation des fautes | Allure | Installation |
|---|---:|---:|---:|---:|
| Individuelle | −56,7 s | −0,16 | +2 % | +3 s |
| Sprint | −30,9 s | +0,19 | +2 % | −3 s |
| Poursuite | −40,0 s | +0,40 | +2 % | −3 s |
| Mass Start | −47,9 s | +0,38 | +2 % | −3 s |

Les gains sont exprimés par rapport à la stratégie de référence (allure et temps d'installation habituels).

L'analyse de sensibilité montre que l'optimiseur sélectionne systématiquement la borne supérieure de l'allure testée. Les valeurs obtenues ne représentent donc pas nécessairement des optima réels.

## 6. Présentation destinée au coureur

Le projet comprend également une présentation PowerPoint destinée directement à Alvar Åkerman :

**`Briefing_Alvar_Akerman.pptx`**

Ce document traduit les résultats des modèles en recommandations opérationnelles :
- Gestion de l'effort avant le tir.
- Adaptation du temps d'installation aux conditions de tir.
- Stratégie spécifique à chaque format.
- Repères de fréquence cardiaque.

La présentation est conçue pour être compréhensible et utilisable par le coureur, sans nécessiter de connaissances en modélisation statistique.

## 7. Limites générales

Les modèles reposent sur des données observationnelles : les relations identifiées ne démontrent pas de causalité.

L'optimisation présente plusieurs simplifications :
- La fatigue cumulative entre les boucles et entre les courses n'est pas explicitement modélisée.
- Le profil spécifique du Col des Aiguilles n'est pas intégré au modèle de performance en ski.
- L'incertitude sur les paramètres n'est pas entièrement propagée dans les simulations.
- L'objectif optimisé est le temps de course, et non directement la probabilité de terminer dans le top 10 du classement général.

Les résultats doivent donc être interprétés comme des scénarios comparatifs et des aides à la décision, plutôt que comme des prédictions garanties.

## 8. Utilisation de l'IA

L'IA a été utilisée tout au long du projet dans le cadre d'un dialogue constant visant à confronter, vérifier et mettre en œuvre les idées proposées.

Les choix méthodologiques, les orientations du projet et les pistes d'analyse ont été discutés avec l'IA, qui a également contribué à leur vérification et à leur amélioration. **L'ensemble du code a été écrit par l'IA**, à partir des consignes, des idées et des arbitrages définis au cours de ces échanges.

Elle a également été utilisée pour le nettoyage et la documentation des scripts, l'ajout de diagnostics et la rédaction du README.