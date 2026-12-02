"""Vérifications des classements et comparaisons de la question 6."""

import os
import sys
import unittest
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
os.chdir(RACINE)
sys.path.insert(0, str(RACINE / "src"))
from q6_bar import classer, diagnostiquer_scores, evaluation_ciblage


class TestQuestion6(unittest.TestCase):
    def test_classement_par_evenement_et_egalite(self):
        data = pd.DataFrame(
            {
                "billet_id": ["b", "a", "c", "d"],
                "evenement_id": ["E1", "E1", "E2", "E2"],
                "cible": [0, 1, 0, 1],
            }
        )
        scores = [0.8, 0.8, 0.1, 0.9]
        classement = classer(data, scores, 1)
        self.assertEqual(
            classement.loc[classement.selectionne, "billet_id"].tolist(), ["a", "d"]
        )
        self.assertEqual(classement.groupby("evenement_id").selectionne.sum().max(), 1)
        inverse = classer(data.iloc[::-1], list(reversed(scores)), 1)
        self.assertEqual(classement.billet_id.tolist(), inverse.billet_id.tolist())
        bilan = evaluation_ciblage(data, scores, 1)
        self.assertEqual(bilan["consommateurs_modele"], 2)
        self.assertEqual(bilan["consommateurs_aleatoire_esperance"], 1.0)
        self.assertEqual(bilan["consommateurs_sans_modele_ordre_id"], 1)

    def test_egalites_et_scores_invalides(self):
        data = pd.DataFrame(
            {
                "billet_id": ["a", "b", "c", "d"],
                "evenement_id": ["E1", "E1", "E2", "E2"],
            }
        )
        bilan = diagnostiquer_scores(data, [0.8, 0.8, 0.9, 0.2], 1)
        self.assertEqual(bilan["evenements_avec_choix"], 2)
        self.assertEqual(bilan["evenements_avec_egalite_a_la_frontiere"], 1)
        with self.assertRaises(ValueError):
            classer(data, [0.1, 1.1, 0.4, 0.7], 1)
        with self.assertRaises(ValueError):
            diagnostiquer_scores(data, [0.8, 0.8, 0.9, 0.2], 0)


if __name__ == "__main__":
    unittest.main()
