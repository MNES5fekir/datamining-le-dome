"""
Question 3 — Trois mois avant la date, combien de billets annoncer au producteur ?

C'est une RÉGRESSION : on prédit un nombre (des billets) et on a la réponse
pour 92 événements passés -> apprentissage supervisé.

Démarche :
  0. Ce qu'on a le droit d'utiliser à J-90 (pas de fuite de données).
  1. Comparer plusieurs modèles sur des événements qu'ils n'ont pas vus :
     validation croisée à 5 paquets, refaite 20 fois avec des tirages
     différents (92 lignes, un seul découpage mentirait). Le point de
     comparaison est le modèle « moyenne ».
  2. Garder le meilleur, contrôler ses résidus.
  3. Donner une fourchette, pas seulement un chiffre, et vérifier qu'elle tient.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modele_ventes import (evenements_modelisables, predictions_hors_echantillon,
                           scores_par_tour)
from nettoyage import charger_billets

ev = evenements_modelisables()
y = ev["billets_vendus"]
print("Événements utilisés :", len(ev))

# ---------------------------------------------------------------------------
# 0. Ce qu'on sait à J-90
# ---------------------------------------------------------------------------
# On pourrait penser à utiliser les premières ventes. Le fichier billets dit
# que c'est impossible : à trois mois de la date, presque rien n'est vendu.
bi = charger_billets(verbose=False)
part_j90 = (bi["achat_jours_avant"] >= 90).mean()
print(f"Billets achetés 90 jours ou plus avant la date : {part_j90:.1%}")
print(f"Délai d'achat médian : {bi['achat_jours_avant'].median():.0f} jours")
# -> à J-90, on ne peut s'appuyer que sur les caractéristiques de la soirée :
#    notoriété, capacité, prix, jour, genre. Toute colonne calculée à partir
#    des ventes (taux de remplissage, billets du fichier billets) serait une
#    fuite : le modèle lirait la réponse.

# ---------------------------------------------------------------------------
# 1. Comparaison des modèles, sur des événements non vus
# ---------------------------------------------------------------------------
base = ["notoriete_artiste", "capacite", "prix_moyen_eur"]
candidats = {
    # Le modèle le plus bête : la moyenne des ventes pour tout le monde.
    "modèle « moyenne »": (DummyRegressor(strategy="mean"), base, "billets"),
    # Le modèle de la question 1 : on prédit le taux, puis x capacité.
    "Q1 : taux de remplissage x capacité": (LinearRegression(), base, "taux"),
    "billets ~ notoriété + capacité": (LinearRegression(), base[:2], "billets"),
    "billets ~ notoriété + capacité + prix": (LinearRegression(), base, "billets"),
    "  + les 6 jours en colonnes": (LinearRegression(), base + ["jour_semaine"], "billets"),
    "  + le seul samedi (oui/non)": (LinearRegression(), base + ["samedi"], "billets"),
    "  + samedi + les 6 genres": (LinearRegression(), base + ["samedi", "genre"], "billets"),
}

# kNN en régression (cours séance 4) : même entrées que le meilleur modèle
# linéaire, standardisées DANS le pipeline (sinon la capacité, qui va jusqu'à
# 15 800, écraserait tout le reste dans la distance).
print("\nkNN : choix de k (MAE moyenne en billets)")
for k in [3, 5, 7, 9, 11, 15, 21]:
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
    p = predictions_hors_echantillon(ev, base + ["samedi"], knn, n_repetitions=10)
    print(f"  k = {k:2d} : {scores_par_tour(ev, p)['MAE'].mean():.0f}")
# k = 5 donne le meilleur score. Attention : il est choisi en regardant ces
# mêmes scores, son résultat est donc un peu flatté (cours : fuite par réglage).
candidats["kNN, k = 5 (standardisé)"] = (
    make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)), base + ["samedi"], "billets")

print("\nErreur sur des événements non vus (20 validations croisées à 5 paquets)")
print(f"{'modèle':40s} {'MAE':>12s} {'RMSE':>6s} {'R²':>6s}")
resultats = {}
for nom, (modele, colonnes, cible) in candidats.items():
    s = scores_par_tour(ev, predictions_hors_echantillon(ev, colonnes, modele, cible))
    resultats[nom] = s.mean()
    print(f"{nom:40s} {s['MAE'].mean():6.0f} ± {s['MAE'].std():3.0f}"
          f" {s['RMSE'].mean():6.0f} {s['R2'].mean():6.2f}")

# Lecture :
# - prédire directement les billets fait mieux que passer par le taux de la Q1 ;
# - les 6 jours en colonnes font moins bien que le seul samedi : 5 colonnes
#   pour 92 événements, le modèle apprend le bruit de chaque jour ;
# - ajouter les 6 genres n'aide pas en moyenne (la question 4 regarde genre
#   par genre) ;
# - kNN ne bat pas la droite, et la droite se lit en français : on la garde.

# ---------------------------------------------------------------------------
# 2. Le modèle retenu
# ---------------------------------------------------------------------------
retenu = base + ["samedi"]
modele = LinearRegression().fit(ev[retenu], y)
coef = dict(zip(retenu, modele.coef_))
print("\nModèle retenu : billets = "
      f"{coef['notoriete_artiste']:.1f} x notoriété "
      f"{coef['capacite']:+.3f} x capacité "
      f"{coef['prix_moyen_eur']:+.1f} x prix "
      f"{coef['samedi']:+.0f} si samedi {modele.intercept_:+.0f}")
print(f"  +10 points de notoriété   : {10 * coef['notoriete_artiste']:+.0f} billets")
print(f"  +1 000 places de capacité : {1000 * coef['capacite']:+.0f} billets")
print(f"  +10 € de prix moyen       : {10 * coef['prix_moyen_eur']:+.0f} billets")
print(f"  un samedi                 : {coef['samedi']:+.0f} billets")

# Les trois prix « plancher » à 18 € (voir nettoyage) : un seul point peut
# déplacer une droite, on vérifie qu'ils ne font pas le coefficient du prix.
sans_plancher = ev[ev["prix_moyen_eur"] > 19]
m_sp = LinearRegression().fit(sans_plancher[retenu], sans_plancher["billets_vendus"])
print(f"  prix, sans les 3 prix plancher : {10 * m_sp.coef_[retenu.index('prix_moyen_eur')]:+.0f}"
      " billets pour +10 €")

# Résidus hors échantillon (moyenne des 20 prévisions de chaque événement)
pred = predictions_hors_echantillon(ev, retenu)
ev["prevision"] = pred.mean(axis=0)
ev["residu"] = y - ev["prevision"]
os.makedirs("data/propre", exist_ok=True)
ev[["evenement_id", "genre", "jour_semaine", "capacite", "notoriete_artiste",
    "prix_moyen_eur", "billets_vendus", "prevision", "residu"]].to_csv(
    "data/propre/q3_previsions_hors_echantillon.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(ev["prevision"], y, alpha=0.7)
lim = [1500, 11000]
axes[0].plot(lim, lim, "--", color="grey")
axes[0].set_xlabel("billets prévus (événement non vu)")
axes[0].set_ylabel("billets réellement vendus")
axes[0].set_title("Prévu contre réel")
axes[1].scatter(ev["prevision"], ev["residu"], alpha=0.7)
axes[1].axhline(0, color="grey", linestyle="--")
axes[1].set_xlabel("billets prévus")
axes[1].set_ylabel("résidu (réel - prévu)")
axes[1].set_title("Résidus : pas de forme ni d'entonnoir")
plt.tight_layout()
plt.savefig("figures/q3_prevu_reel_residus.png", dpi=150)

# ---------------------------------------------------------------------------
# 3. Une fourchette : on se trompe de combien, au pire raisonnable ?
# ---------------------------------------------------------------------------
# On prend les erreurs faites sur des événements non vus, et on lit
# leurs quantiles 10 % et 90 % : 8 soirées sur 10 tombent entre les deux.
residus_tous = (y.values - pred).ravel()
bas, haut = np.quantile(residus_tous, [0.10, 0.90])
print(f"\nFourchette à 80 % : de {bas:+.0f} à {haut:+.0f} billets autour de la prévision")
# Vérification : la fourchette tient-elle tour par tour ?
couverture = [np.mean((y.values - p >= bas) & (y.values - p <= haut)) for p in pred]
print(f"Part des soirées dans la fourchette : {np.mean(couverture):.0%}"
      f" (de {min(couverture):.0%} à {max(couverture):.0%} selon le tirage)")

# ---------------------------------------------------------------------------
# 4. L'outil à donner à la programmation
# ---------------------------------------------------------------------------
def prevoir(notoriete, capacite, prix, samedi):
    x = pd.DataFrame([[notoriete, capacite, prix, samedi]], columns=retenu)
    centre = min(modele.predict(x)[0], capacite)
    return centre, max(centre + bas, 0), min(centre + haut, capacite)


print("\nPrévisions types (prix moyen 72 €) : prévision [fourchette à 80 %]")
for notoriete in [15, 35, 60, 90]:
    for capacite in [6500, 9800, 15800]:
        ligne = f"  notoriété {notoriete:3d}, {capacite:5d} places : "
        for samedi in [0, 1]:
            c, b, h = prevoir(notoriete, capacite, 72, samedi)
            ligne += f"{'samedi ' if samedi else 'semaine'} {c:5.0f} [{b:5.0f}-{h:5.0f}]   "
        print(ligne)
