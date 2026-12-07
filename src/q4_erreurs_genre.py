# Question 4 sur les erreurs de prevision par genre
# On reprend le modele de la question 3
# On ne cherche pas un nouveau modele
# On regarde ses residus genre par genre
# Se tromper beaucoup ce n est pas pareil que se tromper toujours dans le meme sens
# La question parle du deuxieme cas qu on appelle le biais

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from modele_ventes import evenements_modelisables, prevision_hors_echantillon, scores_par_tour


# ETAPE 1 charger et regarder

df = evenements_modelisables()
y = df["billets_vendus"].values
colonnes = ["notoriete_artiste", "capacite", "prix_moyen_eur", "samedi"]
print(df.shape)
print(df["genre"].value_counts())

# Lecture
# Le rap le sport et l humour ont peu de soirees
# Il faudra rester prudent sur ces genres


# ETAPE 2 les residus sur des soirees jamais vues

# Meme methode que la question 3
# Les residus sur les donnees d apprentissage seraient trop petits
previsions = prevision_hors_echantillon(df, colonnes, LinearRegression())
residus = y - previsions

# Un residu positif veut dire que le modele a prevu trop bas
# Un residu negatif veut dire que le modele a prevu trop haut
df["residu"] = residus.mean(axis=0)
df["erreur_abs"] = np.abs(residus).mean(axis=0)

# On reprend la fourchette de la question 3
bas = np.quantile(residus.ravel(), 0.10)
haut = np.quantile(residus.ravel(), 0.90)
df["dans_fourchette"] = ((residus >= bas) & (residus <= haut)).mean(axis=0)


# ETAPE 3 le tableau par genre

df["surestimee"] = (df["residu"] < 0).astype(int)
par_genre = df.groupby("genre").agg(
    soirees=("residu", "size"),
    biais=("residu", "mean"),
    mae=("erreur_abs", "mean"),
    part_surestimee=("surestimee", "mean"),
    dans_fourchette=("dans_fourchette", "mean"),
).sort_values("biais")
print(par_genre.round(2))
print("tous", round(df["residu"].mean()), round(df["erreur_abs"].mean()))

# Lecture
# Sur toute la saison le biais est presque nul
# Le rap a un gros biais negatif
# 11 soirees rap sur 13 vendent moins que prevu
# Le sport a la plus grosse erreur mais dans les deux sens


# ETAPE 4 le biais tient il selon le decoupage

# On recalcule le biais de chaque genre a chaque tour
for genre in par_genre.index:
    masque = (df["genre"] == genre).values
    biais_tours = residus[:, masque].mean(axis=1)
    print(genre, round(biais_tours.min()), round(biais_tours.max()))

# Lecture
# Le biais du rap reste entre moins 512 et moins 398
# Il ne depend donc pas du decoupage


# ETAPE 5 est ce le rap ou la petite salle

# Le rap passe surtout dans la salle de 6500 places
# On compare le rap aux autres genres dans chaque taille de salle
df["groupe"] = np.where(df["genre"] == "rap", "rap", "autres")
print(df.groupby(["capacite", "groupe"])["residu"].agg(["size", "mean"]).round(0))

# Lecture
# En 6500 places les autres genres vendent plus que prevu
# Le rap vend moins que prevu dans la meme salle
# Ce n est donc pas la petite salle qui cause l erreur


# ETAPE 6 une correction pour le rap

# On ajoute la colonne rap oui ou non au modele
# On compare sur des soirees jamais vues
modeles = [
    ["modele Q3", colonnes],
    ["modele Q3 avec le rap", colonnes + ["rap"]],
    ["modele Q3 avec les 6 genres", colonnes + ["genre"]],
]
for nom, cols in modeles:
    s = scores_par_tour(df, prevision_hors_echantillon(df, cols, LinearRegression()))
    print(nom, "MAE", round(s["MAE"].mean()), round(s["MAE"].std()),
          "RMSE", round(s["RMSE"].mean()), "R2", round(s["R2"].mean(), 2))

# Coefficient du rap a artiste salle prix et jour egaux
X = df[colonnes + ["rap"]]
modele = LinearRegression()
modele.fit(X, y)
print(modele.coef_, modele.intercept_)

# Lecture
# La colonne rap fait gagner environ 34 billets d erreur
# Ce gain est plus grand que l ecart entre les tours
# On a choisi le rap en regardant ces residus donc le gain est un peu trop beau
# Les 6 genres ne font rien gagner
# Une soiree rap vend environ 614 billets de moins a conditions egales


# ETAPE 7 le graphique pour la direction

ordre = list(par_genre.index)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# A gauche chaque point est une soiree et le trait noir est le biais
for i, genre in enumerate(ordre):
    r = df.loc[df["genre"] == genre, "residu"]
    axes[0].scatter([i] * len(r), r, alpha=0.6)
    axes[0].hlines(r.mean(), i - 0.3, i + 0.3, color="black", linewidth=2)
axes[0].axhline(0, color="grey", linestyle="--")
axes[0].set_xticks(range(len(ordre)))
axes[0].set_xticklabels(ordre, rotation=20)
axes[0].set_ylabel("residu en billets")
axes[0].set_title("Erreur de prevision par soiree")

# A droite la part des soirees prevues trop haut
axes[1].bar(ordre, par_genre["part_surestimee"] * 100)
axes[1].axhline(50, color="grey", linestyle="--")
axes[1].set_ylabel("pourcentage de soirees surestimees")
axes[1].set_title("50 pour cent veut dire pas de biais")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig("figures/q4_erreurs_par_genre.png", dpi=150)

# Reponse
# Le modele surestime le rap presque a chaque fois
# Les autres genres n ont pas de biais net
# Il faut retirer environ 600 billets aux previsions de rap
# Ou ajouter la colonne rap au modele
