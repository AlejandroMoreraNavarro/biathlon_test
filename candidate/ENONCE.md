# Test technique : stratégie de course en biathlon

## Le contexte

Vous rejoignez le staff performance d'une équipe de biathlon. La saison de Coupe du monde (circuit fictif, hommes) touche à sa fin : 9 étapes ont eu lieu et il reste la **semaine finale**, au Col des Aiguilles (stade à 1 610 m). Elle comprend 4 courses liées :

| Jour | Course | Lien avec les autres |
|---|---|---|
| Mercredi | Individuelle 20 km | |
| Vendredi | Sprint 10 km | fixe l'ordre de départ de la Poursuite |
| Samedi | Poursuite 12,5 km | départ selon le retard au Sprint |
| Dimanche | Mass Start 15 km | 30 partants qualifiés au général et sur l'étape |

Vous disposez de toute la saison écoulée : séries temporelles à 1 Hz, tirs balle par balle, résultats, classements, conditions de course.

## Votre mission

Choisissez **un** des trois coureurs ci-dessous. Les chiffres exacts (rang, points, écarts) sont dans `data/final_week.json`.

- **Coureur A (niveau expert) : Bohdan Boyko (`ATH782`).** 4e du classement général (1326 pts). Objectif proposé : **Finir sur le podium du classement général.**
- **Coureur B (niveau intermédiaire) : Alvar Åkerman (`ATH426`).** 13e du classement général (936 pts). Objectif proposé : **Finir la saison dans le top 10 du classement général.**
- **Coureur C (niveau de base) : Joonas Seppälä (`ATH883`).** 32e du classement général (339 pts). Objectif proposé : **Être qualifié pour la Mass Start du dimanche (30 partants).**

Pour ce coureur, trouvez la stratégie de course qui maximise ses chances d'atteindre son objectif sur la semaine finale, puis expliquez-la-lui. Le pacing (comment répartir l'effort, quand ralentir avant le tir, suivre un groupe ou non), le temps pris au tir, la gestion des 4 courses et les plans B sont à vous. Vous choisissez librement le niveau de détail.

## Ce que vous rendez (dans une semaine)

1. **Une présentation en 3 parties**, que vous présenterez en 30 minutes :
   - **Histoire de modélisation.** Ce que vous avez compris des données, vos modèles, comment vous les avez validés, et ce que vous ne pouvez pas conclure.
   - **Stratégie optimale.** La stratégie retenue pour la semaine, les alternatives écartées et pourquoi, l'ordre de grandeur du gain et son incertitude.
   - **Le plan pour le coureur.** La façon dont vous le présenteriez au coureur lui-même : un document qu'il comprend et peut appliquer en course (repères concrets, situations à anticiper, plans B).
2. **Un dépôt Git** contenant votre code, reproductible (instructions d'exécution, dépendances).

Comptez environ 15 à 20 heures de travail. L'usage d'outils d'IA est autorisé ; indiquez simplement comment vous les avez utilisés.

## Les données (`data/`)

Voir `DICTIONNAIRE.md` pour le détail de chaque champ.

| Fichier | Contenu |
|---|---|
| `athletes.csv` | 60 athlètes : nation, masse, tests de laboratoire d'avant-saison (puissance critique, VO2max, FC max, FC de repos), altitude de résidence |
| `sites.csv`, `course_profiles.csv` | Sites, altitude du stade, profil de chaque parcours (altitude tous les 10 m, nombre de couloirs) |
| `races.csv` | 36 courses publiées : format, date, site, mesures de la station du stade (température, glisse, vent, neige) |
| `results.csv` | Résultats : statut, rang, temps, fautes par tir, points |
| `shots.csv` | Chaque balle : position, touché ou non, instant, poste, temps passé au pas de tir |
| `timeseries/Rxx.parquet` | 1 Hz par athlète : distance et vitesse GPS, altitude GPS, FC, secteur (ski, pas de tir, pénalité) |
| `standings_before_final.csv` | Classement général et par discipline avant la finale |
| `morning_hr.csv` | FC de repos matinale les jours de course |
| `final_week.json` | Programme, parcours, prévisions météo, règles, et situation des coureurs A, B et C |

Les données viennent de capteurs réels de terrain : attendez-vous à du bruit, à des trous et à quelques valeurs aberrantes.

## L'entretien

Après votre présentation, nous discuterons de vos choix. Nous changerons une condition de course (par exemple la météo) pour voir comment vous adaptez le plan, et nous vous poserons quelques questions qualitatives sur les deux autres coureurs, sans calcul à faire.

## Ce que nous regardons

- La rigueur de la démarche : validation, incertitude, distinction entre corrélation et cause.
- La pertinence de la stratégie pour le profil et l'enjeu du coureur choisi.
- La clarté du plan pour le coureur : peut-il l'appliquer en pleine course ?
