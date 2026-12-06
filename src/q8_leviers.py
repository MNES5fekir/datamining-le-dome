"""
Question 8 — Pour chaque type de public, quel levier (abonnement, offre famille,
avant-première, rien) ? Et lequel fait vivre la billetterie ?

Démarche (découverte d'abord, décision ensuite) :
  1. Poids de chaque public : spectateurs, billetterie, bar, et argent qui ne revient pas.
  2. Découverte : qu'est-ce qui fait revenir un spectateur ? On regarde le taux de
     retour selon chaque information, puis on essaie plusieurs algorithmes.
  3. On garde le modèle le plus simple qui explique autant que les autres.
  4. Ce que rapporte un levier de fidélisation, public par public.

Il faut avoir lancé src/q7_segments.py avant (il écrit data/propre/publics_q7.csv).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from nettoyage import DOSSIER_PROPRE, charger_billets, charger_evenements

ORDRE = ["Habitués", "Nouveaux venus", "Anticipateurs", "Loges premium"]
COULEURS = ["#2a78d6", "#eb6834", "#1baf7a"]

bi = charger_billets(verbose=False)
ev = charger_evenements(verbose=False)
publics = pd.read_csv(DOSSIER_PROPRE + "publics_q7.csv")

# On reprend les 683 spectateurs classés en Q7, avec les infos de leur soirée.
d = bi.merge(publics, on="billet_id").merge(
    ev[["evenement_id", "genre", "jour_semaine", "capacite"]], on="evenement_id", how="left")
d["revient"] = d["revient_saison_suivante_01"]
d["depense"] = d["prix_paye_eur"] + d["conso_bar_eur"]
print("Spectateurs étudiés :", len(d), f"| taux de retour global : {d['revient'].mean():.0%}")

# ---------------------------------------------------------------------------
# 1. Poids de chaque public
# ---------------------------------------------------------------------------
# Le fichier billets est un échantillon (environ 7 billets par soirée) :
# on compare des PARTS, jamais des montants totaux.
# « Argent qui ne revient pas » = dépense des spectateurs qui ne reviennent pas
# la saison suivante : c'est ce qu'un levier de fidélisation peut aller chercher.
d["depense_perdue"] = d["depense"] * (1 - d["revient"])
poids = d.groupby("public").agg(
    spectateurs=("billet_id", "size"),
    ca_billets=("prix_paye_eur", "sum"),
    ca_bar=("conso_bar_eur", "sum"),
    perdu=("depense_perdue", "sum"),
    taux_retour=("revient", "mean"),
    depense_moyenne=("depense", "mean"),
).reindex(ORDRE)
for col in ["spectateurs", "ca_billets", "ca_bar", "perdu"]:
    poids["part_" + col] = poids[col] / poids[col].sum()
print("\nPoids de chaque public")
print(poids[["part_spectateurs", "part_ca_billets", "part_ca_bar", "part_perdu",
             "taux_retour", "depense_moyenne"]].round(3).to_string())
# Attention : en loge, la dépense au bar n'est pas mesurée comme ailleurs
# (jamais sous 18 €, sans doute un forfait de loge, voir le nettoyage).
# La part du bar des loges est donc à prendre avec prudence.

fig, ax = plt.subplots(figsize=(10, 5))
series = [("part_spectateurs", "Part des spectateurs"), ("part_ca_billets", "Part du CA billetterie"),
          ("part_perdu", "Part de l'argent qui ne revient pas")]
largeur = 0.27
for i, (col, label) in enumerate(series):
    x = [j + (i - 1) * largeur for j in range(len(ORDRE))]
    ax.bar(x, poids[col] * 100, width=largeur - 0.02, color=COULEURS[i], label=label)
    for xi, v in zip(x, poids[col] * 100):
        ax.text(xi, v, f"{v:.0f} %", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(len(ORDRE)), ORDRE)
ax.set_ylabel("%")
ax.set_title("Poids de chaque public")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig("figures/q8_poids_publics.png", dpi=150)

# ---------------------------------------------------------------------------
# 2. Découverte : qu'est-ce qui fait revenir un spectateur ?
# ---------------------------------------------------------------------------
# a) Taux de retour selon chaque information, une par une.
print("\nTaux de retour selon chaque information")
d["tranche_age"] = pd.cut(d["age"], [0, 25, 35, 45, 100], right=False,
                          labels=["<25", "25-34", "35-44", "45+"])
d["tranche_achat"] = pd.cut(d["achat_jours_avant"], [-1, 14, 30, 60, 90, 200],
                            labels=["<15 j", "15-30 j", "31-60 j", "61-90 j", ">90 j"])
for col in ["deja_venu", "public", "tranche_age", "zone", "genre", "jour_semaine", "tranche_achat"]:
    t = d.groupby(col, observed=True)["revient"].agg(["mean", "size"])
    print(f"  {col:14s} écart max-min : {t['mean'].max() - t['mean'].min():.0%}   ",
          {k: f"{v:.0%}" for k, v in t["mean"].items()})
# Le « déjà venu » écrase tout (80 % contre 44 %). Le seul autre écart net :
# les 45 ans et plus reviennent moins.

# b) On essaie plusieurs algorithmes pour prédire « revient la saison suivante ».
#    Mesure : l'AUC en validation croisée (5 paquets, répétée 5 fois).
#    0,5 = pas mieux que le hasard, 1 = parfait. On mesure sur des spectateurs
#    que le modèle n'a pas vus, sinon un arbre profond aurait l'air excellent.
d["age_complet"] = d["age"].fillna(d["age"].median())
infos = ["deja_venu_01", "age_complet", "prix_paye_eur", "achat_jours_avant", "conso_bar_eur",
         "arrivee_min_avant", "capacite"]
X_tout = pd.get_dummies(d[infos + ["zone", "genre", "jour_semaine"]],
                        columns=["zone", "genre", "jour_semaine"], drop_first=True, dtype=int)
y = d["revient"]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)

essais = {
    "Déjà venu seul": (LogisticRegression(), d[["deja_venu_01"]]),
    "Public de la Q7 seul": (LogisticRegression(), pd.get_dummies(d["public"], drop_first=True, dtype=int)),
    "Déjà venu + âge": (make_pipeline(StandardScaler(), LogisticRegression()), d[["deja_venu_01", "age_complet"]]),
    "Régression logistique, tout": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X_tout),
    "Arbre de décision (3 niveaux), tout": (DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0), X_tout),
    "Arbre de décision (6 niveaux), tout": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=0), X_tout),
    "Forêt aléatoire, tout": (RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=0), X_tout),
}
resultats = {}
print("\nAUC en validation croisée (moyenne ± écart-type)")
for nom, (modele, X) in essais.items():
    scores = cross_val_score(modele, X, y, cv=cv, scoring="roc_auc")
    resultats[nom] = (scores.mean(), scores.std())
    print(f"  {nom:38s} {scores.mean():.3f} ± {scores.std():.3f}")
# Tous les modèles tournent entre 0,67 et 0,71. Avec toutes les infos, on gagne à
# peine 2 points sur « déjà venu » seul, et l'arbre à 6 niveaux fait moins bien
# que celui à 3 : il apprend du bruit. Le plus simple, « déjà venu + âge », fait
# aussi bien que la forêt : c'est lui qu'on garde, il s'explique en une phrase.

res = pd.DataFrame(resultats, index=["auc", "ecart"]).T.sort_values("auc")
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(res.index, res["auc"], xerr=res["ecart"], color="#2a78d6", capsize=3)
ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
ax.set_xlim(0.45, 0.8)
ax.set_xlabel("AUC en validation croisée (0,5 = hasard)")
ax.set_title("Prédire qui revient : les algorithmes testés")
plt.tight_layout()
plt.savefig("figures/q8_algorithmes.png", dpi=150)

# c) Le modèle retenu, lu en clair : taux de retour selon déjà venu et âge.
d["plus_de_45"] = d["age_complet"] >= 45
lecture = d.groupby(["deja_venu", "plus_de_45"])["revient"].agg(["mean", "size"])
print("\nTaux de retour selon déjà venu et âge (45 ans et plus)")
print(lecture.round(3).to_string())

# ---------------------------------------------------------------------------
# 3. Ce que rapporte un levier de fidélisation
# ---------------------------------------------------------------------------
# On ne peut pas mesurer l'effet d'un levier dans ces données (aucune campagne
# passée). On chiffre donc un scénario : +10 points de retour dans le public visé,
# projeté sur 10 000 spectateurs.
SPECTATEURS, HAUSSE = 10_000, 0.10
gain = poids[["part_spectateurs", "taux_retour", "depense_moyenne"]].copy()
gain["spectateurs_en_plus"] = gain["part_spectateurs"] * SPECTATEURS * HAUSSE
gain["ca_en_plus_eur"] = gain["spectateurs_en_plus"] * gain["depense_moyenne"]
print("\nScénario : +10 points de retour, pour 10 000 spectateurs")
print(gain.round({"taux_retour": 3, "spectateurs_en_plus": 0, "ca_en_plus_eur": 0}).to_string())
