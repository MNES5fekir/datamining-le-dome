"""
Question 7 — Combien de types de public fréquentent la salle, et à quoi ressemble chacun ?

Démarche :
  1. On décrit chaque spectateur par six comportements.
  2. On standardise, puis on fait un k-means pour 2 à 10 groupes.
  3. On choisit le nombre de groupes avec le coude et la silhouette.
  4. On vérifie que les groupes sont stables, puis on les décrit et on les nomme.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from nettoyage import DOSSIER_PROPRE, charger_billets

bi = charger_billets()

# ---------------------------------------------------------------------------
# 1. Les variables qui décrivent un spectateur
# ---------------------------------------------------------------------------
# On laisse volontairement de côté revient_saison_suivante : c'est ce qu'on
# compare entre les groupes en Q8. S'en servir pour faire les groupes, ce
# serait tricher. La zone n'est pas utilisée non plus : on la regarde après.
variables = ["age", "prix_paye_eur", "achat_jours_avant", "conso_bar_eur",
             "arrivee_min_avant", "deja_venu_num"]

# On écarte les invitations (payées 0 €, le prix ne veut rien dire) et les billets
# sans conso connue : 17 billets au total.
d = bi[~bi["invitation"]].dropna(subset=["conso_bar_eur"]).copy()
# Âge manquant -> âge médian, pour ne pas perdre ces spectateurs pour une seule info.
d["age"] = d["age"].fillna(d["age"].median())
d["deja_venu_num"] = (d["deja_venu"] == "oui").astype(int)
print("\nSpectateurs utilisés pour la question 7 :", len(d))

# Standardisation : le k-means calcule des distances. Sans ça, le délai
# d'achat (jusqu'à 187 jours) écraserait le « déjà venu » qui vaut 0 ou 1.
X = StandardScaler().fit_transform(d[variables])

# ---------------------------------------------------------------------------
# 2. Combien de groupes ? Coude et silhouette pour k = 2 à 10
# ---------------------------------------------------------------------------
lignes = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
    lignes.append([k, km.inertia_, silhouette_score(X, km.labels_)])
choix = pd.DataFrame(lignes, columns=["k", "inertie", "silhouette"]).set_index("k")
print("\nChoix du nombre de groupes")
print(choix.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(choix.index, choix["inertie"], marker="o", color="steelblue")
axes[0].set_title("Méthode du coude")
axes[0].set_xlabel("nombre de groupes k")
axes[0].set_ylabel("inertie")
axes[1].plot(choix.index, choix["silhouette"], marker="o", color="steelblue")
axes[1].set_title("Silhouette")
axes[1].set_xlabel("nombre de groupes k")
axes[1].set_ylabel("silhouette moyenne")
for ax in axes:
    ax.axvline(4, color="grey", linestyle="--")
plt.tight_layout()
plt.savefig("figures/q7_choix_nombre_groupes.png", dpi=150)

# Silhouette la meilleure à k = 3 (0,21), presque pareille à k = 4 (0,20).
# On garde 4 : le 4e groupe (achat ~3 mois avant) est un vrai public avec une
# action possible derrière (avant-première).
K = 4
km = KMeans(n_clusters=K, n_init=20, random_state=0).fit(X)
d["groupe"] = km.labels_

# ---------------------------------------------------------------------------
# 3. Vérifications avant de faire confiance aux groupes
# ---------------------------------------------------------------------------
# a) Stabilité : on relance avec 10 autres points de départ.
#    Indice de Rand ajusté : 1 = exactement les mêmes groupes.
scores = [adjusted_rand_score(d["groupe"], KMeans(n_clusters=K, n_init=20, random_state=g).fit(X).labels_)
          for g in range(1, 11)]
print(f"\nStabilité (10 autres départs) : indice de Rand ajusté moyen {sum(scores) / len(scores):.2f}")

# b) Sans l'heure d'arrivée (elle change peu d'un spectateur à l'autre).
sans_arrivee = [i for i, v in enumerate(variables) if v != "arrivee_min_avant"]
autre = KMeans(n_clusters=K, n_init=20, random_state=0).fit(X[:, sans_arrivee]).labels_
print(f"Sans l'heure d'arrivée : indice de Rand ajusté {adjusted_rand_score(d['groupe'], autre):.2f}")

# c) Comparaison avec DBSCAN, sur exactement les mêmes données.
#    DBSCAN regroupe les zones denses et met à part (étiquette -1 = « bruit »)
#    les points qui ne sont dans aucune zone dense.
#    min_samples = 12 : environ deux fois le nombre de variables (règle courante).
#    Pour choisir eps, on regarde la distance de chaque spectateur à son 12e voisin.
min_samples = 12
distances = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]
print("\nDBSCAN — distance au 12e voisin (médiane, 90e centile) :",
      round(np.median(distances), 2), round(np.quantile(distances, 0.9), 2))

lignes = []
for eps in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    etiquettes = DBSCAN(eps=eps, min_samples=min_samples).fit(X).labels_
    tailles = pd.Series(etiquettes[etiquettes >= 0]).value_counts().tolist()
    lignes.append([eps, len(tailles), int((etiquettes == -1).sum()), tailles])
comparaison = pd.DataFrame(lignes, columns=["eps", "groupes", "spectateurs_hors_groupe", "tailles"])
print("DBSCAN selon le réglage eps")
print(comparaison.to_string(index=False))
# Résultat : 2 ou 3 groupes seulement (surtout « déjà venu » contre « nouveau »),
# les acheteurs en avance n'apparaissent jamais, les loges au mieux en un groupe de 10 à 25,
# et entre 16 et 443 spectateurs rangés dans aucun groupe selon eps.
# La direction veut une action pour chaque spectateur et nos publics se chevauchent :
# on garde donc le k-means. DBSCAN servira plutôt en Q9 pour repérer les comportements atypiques.

# ---------------------------------------------------------------------------
# 4. Portrait des groupes et noms
# ---------------------------------------------------------------------------
d["revient"] = d["revient_saison_suivante"] == "oui"
d["en_loge"] = d["zone"] == "loge"
profil = d.groupby("groupe").agg(
    effectif=("groupe", "size"),
    age=("age", "mean"),
    prix_paye=("prix_paye_eur", "mean"),
    achat_jours_avant=("achat_jours_avant", "mean"),
    conso_bar=("conso_bar_eur", "mean"),
    arrivee_min_avant=("arrivee_min_avant", "mean"),
    deja_venu=("deja_venu_num", "mean"),
    part_en_loge=("en_loge", "mean"),
    revient=("revient", "mean"),
)
profil["part_public"] = profil["effectif"] / profil["effectif"].sum()

# Les numéros du k-means ne veulent rien dire : on nomme d'après les chiffres.
noms = {}
reste = profil.copy()
noms[reste["part_en_loge"].idxmax()] = "Loges premium"
reste = reste.drop(reste["part_en_loge"].idxmax())
noms[reste["achat_jours_avant"].idxmax()] = "Anticipateurs"
reste = reste.drop(reste["achat_jours_avant"].idxmax())
noms[reste["deja_venu"].idxmax()] = "Habitués"
reste = reste.drop(reste["deja_venu"].idxmax())
noms[reste.index[0]] = "Nouveaux venus"

ordre = ["Habitués", "Nouveaux venus", "Anticipateurs", "Loges premium"]
profil = profil.rename(index=noms).reindex(ordre)
print("\nPortrait des quatre publics")
print(profil.round(2).to_string())

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
graphes = [("deja_venu", "Déjà venus (%)", 100), ("achat_jours_avant", "Achat (jours avant)", 1),
           ("conso_bar", "Dépense au bar (€)", 1), ("revient", "Reviennent la saison suivante (%)", 100)]
couleurs = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
for ax, (col, titre, facteur) in zip(axes.flat, graphes):
    valeurs = profil[col] * facteur
    ax.bar(profil.index, valeurs, color=couleurs)
    for i, v in enumerate(valeurs):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(titre)
    ax.tick_params(axis="x", labelsize=9)
plt.tight_layout()
plt.savefig("figures/q7_portrait_publics.png", dpi=150)

# ---------------------------------------------------------------------------
# 5. On garde le public de chaque spectateur pour la question 8
# ---------------------------------------------------------------------------
os.makedirs(DOSSIER_PROPRE, exist_ok=True)
d["public"] = d["groupe"].map(noms)
d[["billet_id", "public"]].to_csv(DOSSIER_PROPRE + "publics_q7.csv", index=False)
print("\nPublic de chaque spectateur écrit dans", DOSSIER_PROPRE + "publics_q7.csv")
