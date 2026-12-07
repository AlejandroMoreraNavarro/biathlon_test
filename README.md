scripts : 

scripts/hr_dynamic.py : dynamique vitesse → fréquence cardiaque

Rôle. Mesurer, sur les boucles de ski, combien de bpm coûte un surcroît de vitesse, et à quel moment de la boucle il pèse le plus. Sert de brique « FC ~ vitesse » pour modele_course.py.

Commande. python scripts/hr_dynamic.py [--data candidate/data] [--out loops2.parquet] Déterministe (pas d'aléatoire). Chemins indépendants du dossier courant.

Entrées. candidate/data/races.csv (format de course) et candidate/data/timeseries/R*.parquet (1 Hz : athlete_id, t_s, sector, gps_speed_ms, hr_bpm).

Sorties. loops2.parquet (une ligne par boucle conservée) et un rapport console (pentes par format, spec A et B).

Méthode
FC hors [30 ; 220] bpm mise à NaN. Segments = suites de secteurs identiques, par athlète.
Boucle de ski conservée si durée ≥ 240 s et ≥ 70 % de vitesses GPS valides par fenêtre. Dernière boucle de la course retirée (finit à l'arrivée, pas au pas de tir).
Quatre fenêtres de vitesse : v0 = dernière minute, v1, v2 = minutes précédentes, v3 = reste de la boucle. FC de début = moyenne des 10 premières s, FC de fin = moyenne des 10 dernières s.
Vitesse relative lw_k = log-vitesse moins la moyenne du peloton sur la même boucle de la même course et la même fenêtre. Ceci neutralise profil, neige, vent commun.
Régression de hr_end sur lw0..lw3 et hr_start, erreurs-types clusterisées par course :
Spec A : effets fixes (course × boucle) et athlète.
Spec B : variables centrées par athlète × course, effets fixes (course × boucle).
Conversion : coût en s/bpm = L / b (L = durée de la fenêtre, b = pente en bpm par unité de log-vitesse). IC par inversion de l'IC de b ; borne haute infinie si l'IC de b contient 0.



scripts/modele_tir.py : probabilité de toucher par balle

Rôle. Estimer P(touche) en fonction de l'athlète, de la position, du passage, du format, du vent à la station et de deux écarts intra-athlète (temps d'installation, FC des 10 s avant l'arrivée au pas de tir). Fournit predict_hit() à modele_course.py et les niveaux d'athlète au simulateur.

Commande. python scripts/modele_tir.py Déterministe. Import : from modele_tir import load_model, predict_hit.

Entrée. shots_features.parquet (une ligne par balle : race_id, athlete_id, stage, bout, position, format, station_wind_ms, setup_s, hr_pre_pct, hit). Produit par scripts/donnees_par_shot.py, à lancer avant.

Sorties. modele_tir.json (coefficients, moyennes par athlète pour le centrage, niveau et SE par athlète) et un rapport console (validation, coefficients, SE iid vs clusterisées).

Modèle

hit ~ C(athlète) + C(position) + bout + C(format) + vent + setup_c + hr_c (logit).

setup_c = setup_s − moyenne de l'athlète, hr_c = hr_pre_pct − moyenne de l'athlète : on lit des variations intra-athlète.
setup_s = temps entre l'arrivée au pas de tir et la 1re balle. hr_pre_pct = FC moyenne des 10 s avant l'arrivée au pas de tir (donc fin de boucle, pas le moment du tir) / FC max du test. La FC au moment du tir (hr_shot) existe dans le parquet mais n'est pas utilisée.
bout est linéaire (1-based). position et format sont des catégories ; les références valent 0 dans predict_hit, qui refuse donc toute position ou tout format inconnu.
Le niveau d'athlète du JSON correspond à bout = 0, position et format de référence, vent 0, setup_c = hr_c = 0.
Validation

Découpe temporelle : train = étapes ≤ 7, test = étapes ≥ 8 (athlètes vus au train), centrage calculé sur le train seul. Comparaison au modèle « athlète seul » : log-loss, Brier, AUC, calibration moyenne, PR-AUC des ratés, taux de ratés par décile de risque, erreur sur les fautes par passage. Contrôle : predict_hit manuel = statsmodels (200 balles).

Hypothèses
Effets linéaires dans le logit, additifs, identiques pour tous les athlètes.
Vent : valeur à la station de tir, linéaire, sans direction, sans rafales.
Balles sans setup_s ou hr_pre_pct écartées (hypothèse : manquant sans lien avec le résultat).



scripts/modele_course.py : temps de course et fautes attendus

Rôle. Pour un athlète, un format et un vent, donner le temps de course et les fautes attendus, et mesurer l'effet de deux leviers : la vitesse en boucle (x) et le temps d'installation au tir (ds). C'est le simulateur de stratégie utilisé par optim_course.py.

Commande. python scripts/modele_course.py (validation + tableau Åkerman). Import : import modele_course as MC (lit les CSV au chargement).

Prérequis, dans l'ordre. donnees_par_shot.py → shots_features.parquet ; hr_dynamic.py → loops2.parquet ; modele_tir.py (importé).

Entrées. candidate/data/{races,results,athletes}.csv, timeseries/R*.parquet, loops2.parquet, shots_features.parquet. Sortie. Rapport console ; build() renvoie le dictionnaire de modèles M, course_time(M, …) le temps attendu.

Briques (estimées par build())
Ski : log(temps de ski / distance) ~ athlète + course, par format. Niveau de base = moyenne des effets course ; SD résiduelle = « forme du jour ».
Pas de tir : durée médiane par athlète × format × position (repli : médiane format × position). Pénalités (hors individuelle) : a s par passage pénalisé + b s par faute ; individuelle : 60 s par faute.
FC ~ vitesse : effet d'un gain de log-vitesse sur 3 fenêtres (60 dernières s, 60-120 s, reste de la boucle) sur la FC de fin de boucle et la FC moyenne ; deux spécifications A et B (voir hr_dynamic.py).
Tir : modele_tir.predict_hit, avec setup_s + ds et une FC avant tir décalée de dhr_end.
course_time

temps = ski(base + athlète) − gain de vitesse + temps au pas de tir + pénalités attendues. Fautes attendues par passage = 5 × (1 − p) ; P(passage pénalisé) = 1 − p⁵. Le Monte-Carlo (n_mc > 0) tire les fautes (binomiale) et la forme du jour (log-normale).

Validation
Identité de temps : ski + pas de tir + pénalités (+ 60 s/faute en individuelle) doit valoir time_s.
FC ~ vitesse hors échantillon (train étapes ≤ 7, test ≥ 8) : R² intra.
Temps de course hors échantillon : RMSE du modèle contre la moyenne historique de l'athlète (écarts à la moyenne de la course).
Hypothèse fixée à la main (non estimées)

HR_BOUT_SLOPE = 0.10 : la hausse de FC de fin de boucle croît jusqu'à +10 % entre le 1er et le dernier tir. Aucune donnée ne la valide.

scripts/optim_course.py : optimisation allure × temps d'installation

Rôle. Pour chaque format (R37 à R40) et chaque spécification FC (A, B), chercher la combinaison allure / setup qui minimise le temps attendu d'Åkerman, sous une contrainte de FC. Produit les chiffres qui alimentent les conseils.

Commande. python scripts/optim_course.py (après hr_dynamic.py, donnees_par_shot.py). Entrées. Modèles de modele_course.build(). Sorties. optim_course_results.csv (grille principale), optim_course_sensitivity.csv (sensibilité), rapport console.

Méthode
Variables : x0, x1, x2 = gains de log-vitesse sur (60 dernières s, 60-120 s, reste de la boucle), identiques sur toutes les boucles ; ds = variation du setup par passage.
Grille : x de −0,02 à +0,02 par pas de 0,01 (5³ combinaisons), ds de −3 à +3 s par pas de 1 s (7 valeurs) : 875 stratégies par format et spécification.
Objectif : minimiser course_time(...)["time"] (vent prévu de chaque course).
Contrainte : FC moyenne de ski prédite ≤ plafond P95 de l'athlète (hr_ski_ok) ; les stratégies rejetées sont comptées.
Sensibilité : même recherche avec x_max = 0,01 / 0,02 / 0,03.
Contrôles affichés : optimum sur une frontière de grille ; setup optimisé hors plage P1-P99 observée.
Lecture des sorties

delta_time (s) et delta_faults sont des différences par rapport à la stratégie de référence (x = 0, ds = 0, c'est-à-dire l'allure et le setup moyens de l'athlète). dhr = variation de FC au tir en bpm.

Limites (à assumer)
Optima aux bords de grille par construction : plus la grille est large, plus l'optimum s'éloigne. Le modèle est monotone dans l'effort, donc « effort max » n'est pas un résultat, c'est une limite de la grille. Lire la sensibilité à x_max, pas l'optimum seul.
Extrapolation : les valeurs de x et de ds aux extrémités sortent de la zone où les effets ont été estimés (vérifier la plage de setup affichée).
Effets observationnels, non causaux : FC → tir, setup → tir, vitesse → FC.
Contrainte de FC grossière : plafond = P95 de quelques moyennes par course, uniquement sur la FC moyenne de ski ; rien sur la fatigue ni sur la FC de fin de boucle.
Stratégie uniforme : mêmes x sur toutes les boucles et même ds à chaque passage ; pas de modèle d'allure sur le profil du Col des Aiguilles.
Pas d'incertitude : optimum déterministe, sans intervalle (spécification A vs B = seule mesure de robustesse).