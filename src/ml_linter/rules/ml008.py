"""ML008 – Rééchantillonnage avant la séparation (spécification §ML008).

- s.fit_resample(A, y) avec s dans T_RES (SMOTE, RandomOverSampler...) ;
- sklearn.utils.resample(B, replace=True, ...) puis pd.concat(...) ;
dont le résultat est passé à train_test_split ou à une validation croisée.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic, abaisser
from ..i18n import t
from ..lignee import TEST, TRAIN, VAL
from .base import Regle


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


def _confiance_resample(appel):
    """resample(...) : moyenne si replace=True ou sous-ensemble filtré (df[df.y == 1]),
    basse sinon (simple sous-échantillonnage pour aller plus vite)."""
    remise = any(
        kw.arg == "replace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in appel.keywords
    )
    filtre = bool(appel.args) and isinstance(appel.args[0], ast.Subscript) and any(
        isinstance(n, ast.Compare) for n in ast.walk(appel.args[0].slice)
    )
    return "moyenne" if remise or filtre else "basse"


class ML008(Regle):
    code = "ML008"
    titre = "Rééchantillonnage avant la séparation"

    def verifier(self, ctx):
        lignee = ctx.lignee
        if not lignee.separations and not lignee.validations:
            return
        deja = set()
        for aj in lignee.ajustements:
            objet = aj.objet
            if objet.catalogue != "T_RES" or objet.dans_pipeline or aj.ligne in deja:
                continue
            if aj.methode not in ("fit_resample", "resample"):
                continue
            if any(v.etiquette in (TRAIN, VAL, TEST) for v in aj.donnees):
                continue  # rééchantillonnage sur l'entraînement : correct
            # seul le résultat compte : X_r, y_r = SMOTE().fit_resample(X, y)
            evenement = lignee.separation_suivante(aj.ligne, aj.sorties, validations=True)
            if evenement is None:
                continue
            deja.add(aj.ligne)

            if aj.methode == "resample":
                confiance = _confiance_resample(aj.appel)
            else:
                confiance = "haute"
            if not (objet.resolu and evenement.resolu):
                confiance = abaisser(confiance)
            donnees = aj.donnees[0].nom if aj.donnees else "?"
            message = t(ctx.langue, "ML008.message", classe=objet.court, donnees=donnees,
                        lieu=_lieu(ctx, aj.ligne), fonction=evenement.fonction,
                        separation=_lieu(ctx, evenement.ligne))
            yield Diagnostic(
                file=ctx.source.chemin,
                line=aj.ligne,
                column=aj.colonne,
                rule=self.code,
                severity="haute",
                confidence=confiance,
                message=message,
                why=t(ctx.langue, "ML008.why"),
                fix=t(ctx.langue, "ML008.fix"),
            )