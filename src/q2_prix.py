"""
Question 2 — « Augmenter le prix moyen de 10 % ne changerait rien aux ventes. »
Les données permettent-elles de le soutenir ?

Démarche :
  1. On reprend le modèle de la question 1 (notoriété, capacité, samedi) et
     on regarde le coefficient du prix EN PRÉSENCE des autres variables.
     Regarder le prix seul serait trompeur : un artiste connu peut être
     cher ET remplir la salle.
  2. On vérifie que ce coefficient est stable (validation croisée, avec et
     sans les 3 prix plancher, avec et sans le genre).
  3. On simule +10 % de prix sur chaque événement de la saison et on compare
     les billets vendus et le chiffre d'affaires billetterie.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from nettoyage import charger_evenements

ev = charger_evenements(verbose=False)
ev = ev.dropna(subset=["billets_vendus", "notoriete_artiste"]).copy()
ev["samedi"] = (ev["jour_semaine"] == "sam").astype(int)
print("Événements utilisés :", len(ev))
print(f"Prix moyen : de {ev['prix_moyen_eur'].min():.0f} € à {ev['prix_moyen_eur'].max():.0f} €"
      f" (médiane {ev['prix_moyen_eur'].median():.0f} €)")

# Les 3 événements au prix bloqué vers 18 € (repérés au nettoyage)
plancher = ev["evenement_id"].isin(["EV316", "EV320", "EV329"])

colonnes = ["notoriete_artiste", "capacite", "samedi", "prix_moyen_eur"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------------------------------------------------------------
# 0. Le prix tout seul : ce qu'on verrait sans précaution
# ---------------------------------------------------------------------------
corr = ev["prix_moyen_eur"].corr(ev["billets_vendus"])
print(f"\nCorrélation prix / billets vendus (prix seul) : {corr:.2f}")
print("Corrélation du prix avec les autres variables :")
print(ev[["notoriete_artiste", "capacite", "samedi"]].corrwith(ev["prix_moyen_eur"]).round(2))

# ---------------------------------------------------------------------------
# 1. Le prix dans le modèle multivarié
# ---------------------------------------------------------------------------
modele = LinearRegression().fit(ev[colonnes], ev["billets_vendus"])
coef_prix = modele.coef_[colonnes.index("prix_moyen_eur")]
print(f"\nModèle billets ~ notoriété + capacité + samedi + prix")
print(f"  coefficient du prix : {coef_prix:.1f} billets par euro en plus")

# Le prix améliore-t-il la prévision sur des événements non vus ?
sans_prix = cross_val_score(LinearRegression(), ev[colonnes[:-1]], ev["billets_vendus"], cv=cv, scoring="r2")
avec_prix = cross_val_score(LinearRegression(), ev[colonnes], ev["billets_vendus"], cv=cv, scoring="r2")
print(f"  R² validation croisée sans le prix : {sans_prix.mean():.3f}")
print(f"  R² validation croisée avec le prix : {avec_prix.mean():.3f}")

# ---------------------------------------------------------------------------
# 2. Le coefficient est-il stable ?
# ---------------------------------------------------------------------------
# a) On ré-entraîne le modèle sur chacun des 5 paquets d'apprentissage de
#    la validation croisée et on regarde si le coefficient du prix change
#    beaucoup ou change de signe.
coefs = []
for graine in range(20):  # 20 découpages différents = 100 modèles
    kf = KFold(n_splits=5, shuffle=True, random_state=graine)
    for idx_train, _ in kf.split(ev):
        m = LinearRegression().fit(ev[colonnes].iloc[idx_train], ev["billets_vendus"].iloc[idx_train])
        coefs.append(m.coef_[colonnes.index("prix_moyen_eur")])
coefs = np.array(coefs)
print(f"\nCoefficient du prix sur 100 sous-échantillons : de {coefs.min():.1f} à {coefs.max():.1f}"
      f" (toujours négatif : {(coefs < 0).all()})")

# b) Sans les 3 prix plancher
m_sp = LinearRegression().fit(ev.loc[~plancher, colonnes], ev.loc[~plancher, "billets_vendus"])
print(f"Sans les 3 prix plancher : {m_sp.coef_[colonnes.index('prix_moyen_eur')]:.1f} billets par euro")

# c) En ajoutant le genre (le sport est beaucoup moins cher que le reste)
X_genre = pd.get_dummies(ev[colonnes + ["genre"]], drop_first=True, dtype=int)
m_g = LinearRegression().fit(X_genre, ev["billets_vendus"])
print(f"Avec le genre en plus     : {m_g.coef_[list(X_genre.columns).index('prix_moyen_eur')]:.1f} billets par euro")

plt.figure(figsize=(6, 4))
plt.hist(coefs, bins=20, color="steelblue")
plt.axvline(0, color="red", linestyle="--", label="aucun effet")
plt.axvline(coef_prix, color="black", label=f"modèle complet ({coef_prix:.1f})")
plt.xlabel("billets perdus par euro de hausse (coefficient du prix)")
plt.ylabel("nombre de modèles")
plt.title("Coefficient du prix sur 100 sous-échantillons")
plt.legend()
plt.tight_layout()
plt.savefig("figures/q2_stabilite_coef_prix.png", dpi=150)

# ---------------------------------------------------------------------------
# 3. Simulation : +10 % de prix sur toute la saison
# ---------------------------------------------------------------------------
# Attention : 4 événements dépasseraient alors le prix le plus élevé observé
# (137 €). Pour eux le modèle extrapole, on le signale.
hausse = ev[colonnes].copy()
hausse["prix_moyen_eur"] = hausse["prix_moyen_eur"] * 1.10
hors_domaine = (hausse["prix_moyen_eur"] > ev["prix_moyen_eur"].max()).sum()
print(f"\nÉvénements qui sortiraient du domaine observé : {hors_domaine}")

billets_avant = modele.predict(ev[colonnes])
billets_apres = modele.predict(hausse)
ca_avant = (billets_avant * ev["prix_moyen_eur"]).sum()
ca_apres = (billets_apres * hausse["prix_moyen_eur"]).sum()

perte = billets_avant.sum() - billets_apres.sum()
print(f"Billets vendus sur la saison : {perte:.0f} de moins ({-perte / billets_avant.sum():+.1%})")
print(f"  soit en moyenne {perte / len(ev):.0f} billets de moins par soirée")
print(f"Chiffre d'affaires billetterie : {ca_apres / ca_avant - 1:+.1%}")

# Fourchette avec les coefficients les plus faibles et les plus forts trouvés
for c in [coefs.min(), coefs.max()]:
    p = -c * (hausse["prix_moyen_eur"] - ev["prix_moyen_eur"]).sum()
    print(f"  avec un coefficient de {c:.1f} : {p:.0f} billets de moins ({-p / billets_avant.sum():+.1%})")

# Ce que la baisse de fréquentation coûte au bar (fichier billets)
billets = pd.read_csv("data/Dome_billets.csv").drop_duplicates()
conso_moy = billets.loc[billets["zone"] != "loge", "conso_bar_eur"].mean()
print(f"Conso moyenne au bar hors loge : {conso_moy:.2f} € -> manque à gagner bar ≈ {perte * conso_moy:.0f} €")

# Effet selon le prix de départ : la perte en billets grandit avec le prix
ev["billets_perdus"] = billets_avant - billets_apres
ev["tranche_prix"] = pd.cut(ev["prix_moyen_eur"], [0, 50, 75, 100, 140],
                            labels=["< 50 €", "50-75 €", "75-100 €", "> 100 €"])
print("\nBillets perdus par soirée selon le prix de départ")
print(ev.groupby("tranche_prix", observed=True)["billets_perdus"].agg(["mean", "count"]).round(0))

t = ev.groupby("tranche_prix", observed=True)["billets_perdus"].mean()
plt.figure(figsize=(6, 4))
plt.bar(t.index.astype(str), t.values, color="darkorange")
plt.ylabel("billets perdus par soirée")
plt.xlabel("prix moyen actuel")
plt.title("Effet prévu d'une hausse de 10 % du prix")
plt.tight_layout()
plt.savefig("figures/q2_billets_perdus_par_tranche.png", dpi=150)
