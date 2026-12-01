"""Vérifications de la préparation et de l'évaluation de la question 5."""

import os
import sys
import unittest
from pathlib import Path

from sklearn.model_selection import GroupKFold

RACINE = Path(__file__).resolve().parent.parent
os.chdir(RACINE)
sys.path.insert(0, str(RACINE / "src"))
from diagnostic_q5 import VARIANTES, donnees_entrainement, modele_variante
from q5_bar import (
    K_TESTES,
    VARIABLES,
    charger_et_verifier,
    creer_modele,
    evaluer_classes,
    preparer_jeux,
)


class TestQuestion5(unittest.TestCase):
    def test_jointure_et_cibles_inconnues(self):
        data, audit = charger_et_verifier()
        etiquetes, train, test = preparer_jeux(data)
        self.assertEqual(len(data), audit["billets_distincts"])
        self.assertTrue(data.billet_id.is_unique)
        self.assertFalse(data.evenement_id.isna().any())
        self.assertEqual(len(etiquetes), len(train) + len(test))
        self.assertEqual(len(data) - len(etiquetes), audit["conso_inconnue"])

    def test_decoupage_et_validation(self):
        data, _ = charger_et_verifier()
        _, train, test = preparer_jeux(data)
        self.assertTrue(set(train.evenement_id).isdisjoint(test.evenement_id))
        self.assertEqual(set(test.cible), {0, 1})
        for a, v in GroupKFold(5).split(train, train.cible, train.evenement_id):
            self.assertTrue(
                set(train.iloc[a].evenement_id).isdisjoint(train.iloc[v].evenement_id)
            )
            self.assertEqual(set(train.iloc[a].cible), {0, 1})
            self.assertEqual(set(train.iloc[v].cible), {0, 1})
            self.assertLessEqual(max(K_TESTES), len(a))

    def test_variables_futures_exclues(self):
        interdites = {
            "conso_bar_eur",
            "arrivee_min_avant",
            "revient_saison_suivante",
            "billet_id",
            "evenement_id",
            "billets_vendus",
            "taux_remplissage",
        }
        self.assertFalse(interdites.intersection(VARIABLES))
        for nombres, categories in VARIANTES.values():
            self.assertFalse(interdites.intersection(nombres + categories))

    def test_metriques_des_deux_classes(self):
        bilan = evaluer_classes([0, 0, 1, 1, 1], [1, 1, 1, 1, 1])
        self.assertEqual(
            (
                bilan["vrais_negatifs"],
                bilan["faux_positifs"],
                bilan["faux_negatifs"],
                bilan["vrais_positifs"],
            ),
            (0, 2, 0, 3),
        )
        self.assertEqual(bilan["rappel_non_consommateur"], 0)
        self.assertIsNone(bilan["precision_non_consommateur"])
        self.assertEqual(bilan["accuracy_equilibree"], 0.5)

    def test_diagnostic_et_reference(self):
        data, _ = charger_et_verifier()
        _, train, test = preparer_jeux(data)
        self.assertEqual(
            set(donnees_entrainement().evenement_id), set(train.evenement_id)
        )
        self.assertTrue(
            set(donnees_entrainement().evenement_id).isdisjoint(test.evenement_id)
        )
        a, v = next(GroupKFold(5).split(train, train.cible, train.evenement_id))
        nombres, categories = VARIANTES["reference"]
        modele = creer_modele(5).fit(train.iloc[a], train.iloc[a].cible)
        variante = modele_variante(nombres, categories).fit(
            train.iloc[a], train.iloc[a].cible
        )
        self.assertEqual(
            modele.predict(train.iloc[v]).tolist(),
            variante.predict(train.iloc[v]).tolist(),
        )


if __name__ == "__main__":
    unittest.main()
