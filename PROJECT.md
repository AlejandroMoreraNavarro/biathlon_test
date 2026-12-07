# PROJECT.md — Biathlon, semaine finale

## 1. Objectif
- Staff performance d'une équipe masculine de biathlon (circuit fictif). Après 9 étapes (36 courses), il reste la semaine finale au Col des Aiguilles (1 610 m) : 4 courses liées, `R37` à `R40`.
- Athlète cible : Alvar Åkerman (`ATH426`), 13e au général avec 936 pts (-38 pts sur le 10e, +191 pts sur le 25e, -785 pts sur le leader).
- But : finir top 10 après `R40` (`general_rank <= 10`).
- Critère : maximiser $P(\text{rang\_final} \le 10)$, pas l'espérance de points ni le classement moyen.

## 2. Programme et couplages
| Course | Date | Format | Tirs | Faute | Météo prévue |
|---|---|---|---|---|---|
| R37 | 2027-03-18 | Individuelle 20 km, départ décalé | 4 (C-D-C-D) | +60 s | -6,0 °C, 4,6 m/s |
| R38 | 2027-03-20 | Sprint 10 km, départ décalé | 2 (C-D) | 150 m | -5,0 °C, 1,9 m/s |
| R39 | 2027-03-21 | Poursuite 12,5 km | 4 (C-C-D-D) | 150 m | -6,0 °C, 2,2 m/s |
| R40 | 2027-03-22 | Mass Start 15 km, 30 partants | 4 (C-C-D-D) | 150 m | -9,0 °C, 1,3 m/s |

- C = couché (`prone`, cible 45 mm), D = debout (`standing`, cible 115 mm). 5 cibles à 50 m.
- R38 → R39 : les 60 premiers du Sprint partent en Poursuite, avec un départ égal à leur retard au Sprint (arrondi à 0,1 s).
- R40 : top 25 du général avant la course + 5 meilleurs non qualifiés aux points de l'étape.
- Points par rang (1 à 40) : `[90, 75, 60, 50, 45, 40, 36, 34, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]`, 0 au-delà.
- Les prévisions météo ne sont pas garanties.
- Source de vérité pour les règles : `final_week.json`.

## 3. Données
Durées en secondes. `t_s` = temps depuis le départ de l'athlète, `clock_s` = horloge commune de la course.

- `athletes.csv` : `athlete_id`, `name`, `nation` (fartage par équipe), `mass_kg`, `cp_test_w` (erreur ~3 %), `vo2max_test`, `hr_max_test_bpm`, `hr_rest_bpm`, `residence_altitude_m`.
- `races.csv` : `race_id`, `stage`, `format`, `site`, `date`, `distance_km`, `station_air_temp_c`, `station_snow_temp_c`, `station_glide_index` (100 = réf., bruité), `station_wind_ms` (mesure station, peut différer du pas de tir), `snow_condition`.
- `results.csv` : `race_id`, `athlete_id`, `bib`, `start_offset_s`, `status` (`FIN`/`DNF`/`DNS`), `rank`, `time_s`, `misses_total`, `misses_boutN`, `points`.
- `shots.csv` : `race_id`, `athlete_id`, `bout`, `position`, `shot` (1-5), `hit` (0/1), `shot_time_race_s`, `station` (1-30), `range_arrival_race_s`, `range_time_s`.
- `timeseries/Rxx.parquet` (1 Hz) : `race_id`, `athlete_id`, `t_s`, `clock_s`, `sector` (`ski`/`range`/`penalty`), `gps_distance_m` (biais possible, trous), `gps_speed_ms`, `gps_altitude_m` (bruité), `hr_bpm` (coupures/artefacts possibles).
- `course_profiles.csv` : profils altimétriques de référence (à privilégier sur l'altitude GPS).
- `morning_hr.csv` : `date`, `athlete_id`, `morning_hr_bpm` (FC de repos au réveil les jours de course).
- `final_week.json` : règles, classement actuel, programme, prévisions.

## 4. Contraintes opérationnelles sur la stratégie
Une stratégie ne doit utiliser que des informations accessibles en course :
- Sa propre FC (montre, retard ~2 s), son temps, son numéro de tour.
- Temps intermédiaires criés par le coach (~1 tour de retard en départ par intervalles ; en direct au pas de tir en départ groupé).
- En départ groupé (Poursuite, Mass Start) : adversaires devant/derrière, écarts visuels.
- Résultats de ses propres tirs, classement live affiché au stade.

Interdit : toute stratégie dépendant d'une information inaccessible (ex. vent exact du pas de tir d'un adversaire lointain).

## 5. Feuille de route
1. **Nettoyage** des séries 1 Hz : artefacts `hr_bpm`, pertes GPS, recalage sur `course_profiles.csv`. Documenter chaque règle et son impact sur les métriques agrégées.
2. **Exploration** d'`ATH426` et des rivaux (rangs 8–16) : vitesse de ski, précision couché/debout, temps au pas de tir, sensibilité à l'altitude, variabilité de `morning_hr_bpm`.
3. **Modèle de ski** : allure / puissance relative (pente, masse, glisse/neige, altitude site vs résidence, dérive cardiaque, effet peloton en Poursuite/Mass Start).
4. **Modèle de tir** : P(hit) selon `position`, effet aléatoire athlète (modèle hiérarchique/mixte), `range_time_s`, FC d'approche, vent (station + bruit local).
5. **Simulateur Monte Carlo** `R37` → `R40` : athlète + peloton complet, couplages et points respectés, code modulaire et paramétrable (vent, glisse, neige) pour relancer des scénarios en soutenance.
6. **Optimisation et validation** : stratégies actionnables par course (allure par boucle, compromis vitesse/précision, suivre ou non un groupe) évaluées sur $P(\text{rang\_final} \le 10)$ avec intervalles de confiance. Découpage temporel strict (ex. train étapes 1–7, test étapes 8–9), calibration des tirs (Brier, courbe de calibration), comparaison à une baseline simple.

## 6. Pièges spécifiques
- **`range_time_s` élevé** : peut venir d'un athlète essoufflé, d'une rafale ou d'une reprise de visée après faute, pas seulement d'un choix de tirer lentement. Contrôler FC d'approche, vent et athlète avant toute interprétation causale.
- **Petit échantillon** (36 courses par athlète) : shrinkage / effets mixtes, incertitude des paramètres propagée dans les simulations.
- **Fuite temporelle** : ne jamais évaluer sur des courses futures vues à l'entraînement (attention à `morning_hr_bpm` et à la fatigue cumulée).

## 7. Structure de code
- `src/cleaning.py` : chargement et nettoyage reproductible.
- `src/models_ski.py` : calibration et prédiction des temps de ski.
- `src/models_shooting.py` : calibration et prédiction des tirs.
- `src/simulator.py` : moteur Monte Carlo paramétrable.
- `notebooks/` ou `scripts/` : exploration, validation temporelle, figures.
- `AI_LOG.md` : journal d'usage de l'IA (format défini dans `GEMINI.md`).