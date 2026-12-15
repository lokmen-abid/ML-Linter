"""ML005 – Sélection de variables avant la séparation."""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic, abaisser
from ..i18n import t
from ..lignee import TEST, TRAIN, VAL
from .base import Regle

METHODES = {"fit", "fit_transform", "partial_fit"}


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


def _court(texte, taille=60):
    return texte if len(texte) <= taille else texte[: taille - 3] + "..."


class ML005(Regle):
    code = "ML005"
    titre = "Sélection de variables avant la séparation"

    def verifier(self, ctx):
        lignee = ctx.lignee
        if not lignee.separations:
            return
        deja = set()
        for aj in lignee.ajustements:
            objet = aj.objet
            if objet.catalogue != "T_SEL" or objet.dans_pipeline or aj.ligne in deja:
                continue
            if any(v.etiquette in (TRAIN, VAL, TEST) for v in aj.donnees):
                continue
            classe = aj.methode in METHODES
            if classe:
                suivies = list(aj.donnees) + list(aj.sorties)
                for tr in lignee.transformations:
                    if tr.objet is objet and tr.ligne >= aj.ligne:
                        suivies += tr.sorties
            elif aj.methode in ("corr", "corrwith") or objet.court == aj.methode:
                suivies = list(aj.sorties)
            else:
                continue
            separation = lignee.separation_suivante(aj.ligne, suivies)
            if separation is None:
                continue
            deja.add(aj.ligne)

            confiance = "haute" if classe else "moyenne"
            if not (objet.resolu and separation.resolu):
                confiance = abaisser(confiance)
            lieux = dict(lieu=_lieu(ctx, aj.ligne), separation=_lieu(ctx, separation.ligne))
            if classe:
                donnees = aj.donnees[0].nom if aj.donnees else "?"
                message = t(ctx.langue, "ML005.message", classe=objet.court, donnees=donnees, **lieux)
            else:
                message = t(ctx.langue, "ML005.message_colonnes",
                            calcul=_court(ast.unparse(aj.appel)), **lieux)
            yield Diagnostic(
                file=ctx.source.chemin,
                line=aj.ligne,
                column=aj.colonne,
                rule=self.code,
                severity="haute",
                confidence=confiance,
                message=message,
                why=t(ctx.langue, "ML005.why"),
                fix=t(ctx.langue, "ML005.fix"),
            )