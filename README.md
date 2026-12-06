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