"""ML001 – Prétraitement ajusté avant la séparation."""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic, abaisser
from ..i18n import t
from ..lignee import TEST, TRAIN, VAL
from .base import Regle

CATALOGUES = ("T_STAT", "T_SUP")
METHODES = {"fit", "fit_transform", "partial_fit"}
TARGET_ENCODER_SKLEARN = "sklearn.preprocessing.TargetEncoder"


def _exclu(aj, lignee):
    objet = aj.objet
    if objet.catalogue not in CATALOGUES or objet.dans_pipeline:
        return True
    pandas = objet.classe.startswith("pandas.")
    if not pandas and aj.methode not in METHODES:
        return True
    # TargetEncoder de scikit-learn : fit_transform fait une validation croisée interne
    if objet.classe == TARGET_ENCODER_SKLEARN and aj.methode == "fit_transform":
        return True
    if objet.court == "LinearDiscriminantAnalysis" and aj.methode == "fit":
        if not any(tr.objet is objet for tr in lignee.transformations):
            return True
    return any(v.etiquette in (TRAIN, VAL, TEST) for v in aj.donnees)


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


class ML001(Regle):
    code = "ML001"
    titre = "Prétraitement ajusté avant la séparation"

    def verifier(self, ctx):
        lignee = ctx.lignee
        if not lignee.separations:
            return
        ancetres = []
        for s in lignee.separations:
            ids = set()
            for v in s.entrees:
                ids.update(id(a) for a in lignee.ancetres(v))
            ancetres.append((s, ids))

        deja = set()
        for aj in lignee.ajustements:
            if aj.ligne in deja or _exclu(aj, lignee):
                continue
            suivies = list(aj.donnees) + list(aj.sorties)
            for tr in lignee.transformations:
                if tr.objet is aj.objet and tr.ligne >= aj.ligne:
                    suivies += tr.sorties
            separation = next(
                (s for s, ids in ancetres
                 if s.ligne >= aj.ligne and any(id(v) in ids for v in suivies)),
                None,
            )
            if separation is None:
                continue
            deja.add(aj.ligne)

            objet = aj.objet
            supervise = objet.catalogue == "T_SUP"
            confiance = "haute"
            if not (objet.resolu and separation.resolu):
                confiance = abaisser(confiance)
            donnees = aj.donnees[0].nom if aj.donnees else "?"
            if objet.classe.startswith("pandas."):
                message = t(ctx.langue, "ML001.message_pandas",
                            stat=f"{ast.unparse(aj.appel.func.value)}.{aj.methode}()",
                            lieu=_lieu(ctx, aj.ligne), separation=_lieu(ctx, separation.ligne))
            else:
                message = t(ctx.langue, "ML001.message",
                            classe=objet.court, methode=aj.methode, donnees=donnees,
                            lieu=_lieu(ctx, aj.ligne), separation=_lieu(ctx, separation.ligne))
            yield Diagnostic(
                file=ctx.source.chemin,
                line=aj.ligne,
                column=aj.colonne,
                rule=self.code,
                severity="haute" if supervise else "moyenne",
                confidence=confiance,
                message=message,
                why=t(ctx.langue, "ML001.why_sup" if supervise else "ML001.why_stat"),
                fix=t(ctx.langue, "ML001.fix"),
            )