"""
Chargement et nettoyage des fichiers du Dôme.

Chaque décision est écrite en commentaire, en une phrase,
comme le demande la consigne (corriger, écarter ou signaler).

Lancé seul (python src/nettoyage.py), le script affiche les contrôles
et écrit les deux fichiers nettoyés dans data/propre/.
Les fichiers d'origine dans data/ ne sont jamais modifiés.
"""
import os

import numpy as np
import pandas as pd

DOSSIER_DATA = "data/"
DOSSIER_PROPRE = "data/propre/"


# ===========================================================================
# 1. Fichier événements
# ===========================================================================
def charger_evenements(verbose=True):
    ev = pd.read_csv(DOSSIER_DATA + "Dome_evenements.csv")
    n_depart = len(ev)

    # 1) Doublons : EV331 et EV340 apparaissent deux fois à l'identique.
    # Décision : ÉCARTER la copie, sinon ces deux événements comptent double.
    ev = ev.drop_duplicates()

    # 2) billets_vendus = 0 pour EV303, EV355 et EV374, alors que le fichier
    # billets contient des billets vendus pour ces trois soirées.
    # Décision : CORRIGER en valeur manquante (NaN), car 0 est impossible ici.
    ev.loc[ev["billets_vendus"] == 0, "billets_vendus"] = np.nan

    # 3) notoriete_artiste manquante pour EV303 et EV362.
    # Décision : SIGNALER, et écarter ces lignes seulement dans les analyses
    # qui utilisent la notoriété (on n'invente pas une notoriété).

    # 4) notoriete_artiste vaut exactement 100 pour 9 événements :
    # l'échelle semble plafonnée à 100.
    # Décision : SIGNALER et garder, l'effet de la notoriété en haut de
    # l'échelle est donc probablement sous-estimé.

    # 5) prix_moyen_eur bloqué vers 18 € pour EV316, EV320 et EV329, alors que
    # des billets y sont payés jusqu'à 3 fois plus cher.
    # Décision : SIGNALER et garder (valeur plancher probable). Vérifié en Q3 :
    # les retirer ne change pas l'effet du prix dans la prévision des ventes.

    # 6) jour_semaine ne correspond pas au jour réel de la colonne date
    # pour la grande majorité des événements (voir controle_jour_date).
    # Décision : SIGNALER ; on garde les deux versions. En Q3 on constate que
    # seul le samedi de jour_semaine améliore la prévision, pas celui de la
    # date : c'est donc plutôt la colonne date qui est douteuse.
    jours = {0: "lun", 1: "mar", 2: "mer", 3: "jeu", 4: "ven", 5: "sam", 6: "dim"}
    ev["date"] = pd.to_datetime(ev["date"])
    ev["jour_date"] = ev["date"].dt.dayofweek.map(jours)

    # 7) Aucune vente au-dessus de la capacité (contrôlé), une seule soirée
    # pile à capacité (EV348, complet). Rien à corriger.

    # Variable cible du remplissage : part de la salle vendue (entre 0 et 1).
    # On divise par la capacité car les salles n'ont pas la même taille.
    ev["taux_remplissage"] = ev["billets_vendus"] / ev["capacite"]

    if verbose:
        print("Événements :", n_depart, "lignes ->", len(ev), "après doublons")
        print("  billets_vendus manquants :", ev["billets_vendus"].isna().sum())
        print("  notoriété manquante      :", ev["notoriete_artiste"].isna().sum())
        print("  notoriété à 100          :", (ev["notoriete_artiste"] == 100).sum())
        print("  ventes > capacité        :", (ev["billets_vendus"] > ev["capacite"]).sum())
    return ev


def controle_jour_date(ev):
    """Part des événements dont jour_semaine correspond à la date."""
    accord = (ev["jour_semaine"] == ev["jour_date"]).mean()
    print(f"jour_semaine cohérent avec la date : {accord:.1%} des événements")
    return accord


# ===========================================================================
# 2. Fichier billets
# ===========================================================================
# Rayons (en m, depuis le centre de la salle) observés pour chaque zone.
# Ils servent à contrôler que chaque billet est bien placé dans sa zone.
ANNEAUX = {"fosse": (0, 18), "loge": (20, 24),
           "gradin bas": (24, 38), "gradin haut": (44, 62.5)}


def charger_billets(verbose=True):
    bi = pd.read_csv(DOSSIER_DATA + "Dome_billets.csv")
    n_depart = len(bi)

    # 1) Doublons : 120 lignes sont la copie exacte d'une autre (même billet_id,
    # mêmes valeurs partout).
    # Décision : ÉCARTER les copies, un billet ne se vend qu'une fois -> 700 billets.
    bi = bi.drop_duplicates()
    assert bi["billet_id"].is_unique  # plus aucun identifiant en double

    # 2) Tous les evenement_id existent dans le fichier événements (contrôlé
    # dans controles_billets). Rien à écarter.

    # 3) prix_paye_eur = 0 pour 3 billets (fosse, gradin haut).
    # Décision : SIGNALER et garder (invitations probables) : ils comptent
    # comme des spectateurs, mais on les sort de tout calcul sur le prix.
    bi["invitation"] = bi["prix_paye_eur"] == 0

    # 4) prix_paye_eur = 12,00 € exactement pour 26 billets, alors qu'aucun
    # billet n'est vendu entre 0 et 12 € : c'est un prix plancher (tarif réduit).
    # Décision : SIGNALER et garder, c'est un vrai prix payé.

    # 5) age = 12 pour 36 billets, contre 7 billets à 13 ans : un pic à la
    # valeur minimale du fichier. Ces « 12 ans » achètent des loges et des
    # billets à 174 € : c'est la valeur par défaut du formulaire, pas un âge.
    # Décision : CORRIGER en valeur manquante (NaN).
    bi["age_saisi_12"] = bi["age"] == 12
    bi.loc[bi["age"] == 12, "age"] = np.nan

    # 6) age manquant pour 14 billets (50 avec la correction précédente).
    # Décision : SIGNALER, on n'invente pas un âge.

    # 7) conso_bar_eur manquante pour 14 billets (une fois les doublons retirés).
    # Décision : SIGNALER et laisser vide : une donnée absente n'est pas une
    # consommation nulle (les vrais 0 € existent : 72 billets).

    # 8) conso_bar_eur en loge : 28 € en moyenne contre 5 à 6 € ailleurs, sans
    # aucune valeur sous 18 €. Ce n'est pas la même unité de mesure (forfait de
    # loge, ou consommation de toute la loge rapportée à un billet).
    # Décision : SIGNALER ; les loges sont analysées à part dès qu'on parle du bar.

    # 9) arrivee_min_avant négatif pour 30 billets : le spectateur est entré
    # après le début. L'unité est donc « minutes AVANT le début », signe compris.
    # Décision : GARDER, les retardataires font partie de la question 9.
    # 4 billets valent exactement -20 et aucun n'est en dessous : le système
    # semble plafonner les retards à 20 min. SIGNALÉ.
    bi["retard"] = bi["arrivee_min_avant"] < 0

    # 10) Positions x_salle_m / y_salle_m : en mètres depuis le centre de la
    # salle. Chaque zone forme un anneau net (voir ANNEAUX) et aucun billet
    # n'est hors de l'anneau de sa zone (contrôlé). Rien à corriger.
    bi["distance_centre_m"] = np.hypot(bi["x_salle_m"], bi["y_salle_m"])

    # 11) Colonnes oui/non converties en 0/1 pour pouvoir calculer des taux.
    for col in ["deja_venu", "revient_saison_suivante"]:
        bi[col + "_01"] = (bi[col] == "oui").astype(int)

    if verbose:
        print("Billets :", n_depart, "lignes ->", len(bi), "après doublons")
        print("  invitations (0 €)        :", bi["invitation"].sum())
        print("  prix plancher à 12 €     :", (bi["prix_paye_eur"] == 12).sum())
        print("  âge à 12 passé en NaN    :", bi["age_saisi_12"].sum(),
              "-> âges manquants :", bi["age"].isna().sum())
        print("  conso bar manquante      :", bi["conso_bar_eur"].isna().sum())
        print("  arrivés après le début   :", bi["retard"].sum(),
              "dont plafonnés à -20 min :", (bi["arrivee_min_avant"] == -20).sum())
    return bi


def controles_billets(bi, ev):
    """Contrôles de cohérence entre les deux fichiers et sur les positions."""
    inconnus = set(bi["evenement_id"]) - set(ev["evenement_id"])
    print("Billets dont l'événement est inconnu :", len(inconnus))

    hors_zone = 0
    for zone, (rmin, rmax) in ANNEAUX.items():
        d = bi.loc[bi["zone"] == zone, "distance_centre_m"]
        hors_zone += ((d < rmin) | (d > rmax)).sum()
    print("Billets placés hors de l'anneau de leur zone :", hors_zone)

    # Le fichier billets est un échantillon : environ 7 billets par soirée
    # pour plus de 5 000 vendus. On raisonne donc en PARTS, jamais en effectifs.
    par_soiree = bi.groupby("evenement_id").size()
    print(f"Billets par soirée dans l'échantillon : médiane {par_soiree.median():.0f}"
          f" (de {par_soiree.min()} à {par_soiree.max()})")


if __name__ == "__main__":
    ev = charger_evenements()
    controle_jour_date(ev)
    print()
    bi = charger_billets()
    controles_billets(bi, ev)

    os.makedirs(DOSSIER_PROPRE, exist_ok=True)
    ev.to_csv(DOSSIER_PROPRE + "evenements_propres.csv", index=False)
    bi.to_csv(DOSSIER_PROPRE + "billets_propres.csv", index=False)
    print("\nFichiers nettoyés écrits dans", DOSSIER_PROPRE)
