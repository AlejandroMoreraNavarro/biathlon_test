# Dictionnaire des données

Toutes les heures sont en secondes. `t_s` = temps depuis le départ de l'athlète ; `clock_s` = horloge commune de la course (0 = premier départ).

## athletes.csv
| Champ | Unité | Description |
|---|---|---|
| athlete_id | | identifiant |
| name | | nom de l'athlète |
| nation | | équipe nationale (le fartage est préparé par équipe) |
| mass_kg | kg | masse mesurée en début de saison |
| cp_test_w | W | puissance critique estimée par un test de laboratoire d'avant-saison (erreur de mesure ~3 %) |
| vo2max_test | ml/kg/min | VO2max au même test |
| hr_max_test_bpm | bpm | FC maximale au test |
| hr_rest_bpm | bpm | FC de repos de référence |
| residence_altitude_m | m | altitude où l'athlète vit et s'entraîne |

## races.csv (mesures de la station météo du stade, pas du pas de tir)
| Champ | Unité | Description |
|---|---|---|
| race_id, stage, format, site, date, distance_km | | identification |
| station_air_temp_c | °C | température de l'air |
| station_snow_temp_c | °C | température de la neige |
| station_glide_index | | indice de glisse (100 = référence ; plus haut = plus rapide), mesure ponctuelle bruitée |
| station_wind_ms | m/s | vent moyen à la station (le vent au pas de tir peut différer) |
| snow_condition | | froide/sèche, transformée, humide |

## results.csv
| Champ | Description |
|---|---|
| bib | dossard |
| start_offset_s | heure de départ sur l'horloge de course (départ par intervalles, retard en Poursuite, 0 en Mass Start) |
| status | FIN (classé), DNF (abandon), DNS (non partant) |
| rank, time_s | rang et temps officiel (Individuelle : temps de ski + 60 s par faute ; Poursuite et Mass Start : temps depuis son propre départ) |
| misses_total, misses_boutN | fautes au total et à chaque passage au tir |
| points | points de Coupe du monde (barème dans final_week.json) |

## shots.csv
| Champ | Description |
|---|---|
| bout, position, shot | passage au tir (1..), couché (prone) ou debout (standing), balle 1-5 |
| hit | 1 touché, 0 manqué |
| shot_time_race_s | instant du tir, en temps de course de l'athlète |
| station | poste de tir (1-30) |
| range_arrival_race_s | entrée dans la zone de tir |
| range_time_s | temps total dans la zone de tir (entrée → sortie) |

## timeseries/Rxx.parquet (1 Hz)
| Champ | Unité | Description |
|---|---|---|
| race_id, athlete_id, t_s, clock_s | | |
| sector | | ski, range (zone de tir), penalty (anneau de pénalité), d'après les tapis de chronométrage |
| gps_distance_m | m | distance cumulée par la montre GPS (biais possible de quelques %) ; vide si signal perdu |
| gps_speed_ms | m/s | vitesse GPS |
| gps_altitude_m | m | altitude GPS (bruitée ; utilisez de préférence course_profiles.csv) |
| hr_bpm | bpm | fréquence cardiaque de la ceinture (coupures et artefacts possibles) |

## morning_hr.csv
FC de repos mesurée au réveil les jours de course (`date`, `athlete_id`, `morning_hr_bpm`).

## final_week.json
Programme de la semaine finale, prévisions météo (non garanties), règles (barème de points, Poursuite, Mass Start, pénalités), situation des coureurs A, B, C (rang, points, écarts) et objectif proposé.

## Informations disponibles pendant une course (pour construire votre plan)
- Sa propre FC (montre, ~2 s de retard), son temps de course, ses tours.
- Temps intermédiaires criés par le coach : avec environ un tour de retard en départ par intervalles, en direct au pas de tir en départ groupé.
- En départ groupé : qui est devant et derrière, et à quelle distance.
- Le résultat de ses propres tirs. Le classement live est affiché au stade.
