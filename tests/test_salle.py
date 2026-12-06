"""Tests de la question 9 (salle, arrivées, comportements atypiques).

Travail réalisé par sybel ashley. Lancer depuis la racine du dépôt : python -m pytest
"""
import numpy as np
import pandas as pd

from src import donnees, salle


def _billets():
    _, bi = donnees.charger_propres()
    return bi


def test_arrivees_par_zone_somme_a_un():
    tab = salle.arrivees_par_zone(_billets())
    assert abs(tab.values.sum() - 1) < 1e-9
    assert set(tab.index) == {"fosse", "loge", "gradin bas", "gradin haut"}


def test_arrivees_par_zone_tranches_de_10_minutes():
    d = pd.DataFrame({
        "zone": ["fosse", "fosse", "loge"],
        "arrivee_min_avant": [23.0, 27.0, -5.0],
    })
    tab = salle.arrivees_par_zone(d, pas_minutes=10)
    # 23 et 27 tombent dans la tranche 20 ; -5 dans la tranche -10
    assert tab.loc["fosse", 20.0] == 2 / 3
    assert tab.loc["loge", -10.0] == 1 / 3


def test_distances_k_voisins_triees_et_positives():
    d = salle.distances_k_voisins(_billets(), k=8)
    assert len(d) == 700
    assert (np.diff(d) >= 0).all()
    assert (d >= 0).all()


def test_detection_reproductible_et_etiquettes_valides():
    bi = _billets()
    g1 = salle.detecter_atypiques(bi, eps=1.2, min_samples=8)
    g2 = salle.detecter_atypiques(bi, eps=1.2, min_samples=8)
    assert (g1 == g2).all()
    assert g1.index.equals(bi.index)
    assert (g1 >= -1).all()


def test_decrire_atypiques_deux_lignes_et_parts_coherentes():
    bi = _billets()
    g = salle.detecter_atypiques(bi, eps=1.2, min_samples=8)
    profil = salle.decrire_atypiques(bi, g)
    assert list(profil.index) == ["atypiques", "autres"]
    assert profil["effectif"].sum() == len(bi)
    assert abs(profil["part"].sum() - 1) < 1e-9
