"""ML007 – Vectoriseur de texte ajusté avant la séparation (spécification §ML007).

Même logique que ML001, avec les classes T_TXT :
- v.fit(docs) / v.fit_transform(docs) : TfidfVectorizer, CountVectorizer, TfidfTransformer ;
- tok.fit_on_texts(docs) : Tokenizer de Keras ;
- couche.adapt(docs) : TextVectorization de Keras ;
puis train_test_split reçoit docs, une donnée dérivée, ou la sortie du vectoriseur.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic
from ..i18n import t
from ..lignee import TEST, TRAIN, VAL
from .base import Regle

SKLEARN = {"fit", "fit_transform", "partial_fit"}
KERAS = {"fit_on_texts", "adapt"}


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


def _rien_appris(ctx, objet):
    """Vocabulaire fourni et pas de poids IDF : le vectoriseur n'apprend rien des documents."""
    for n in ast.walk(ctx.arbre):
        if (isinstance(n, ast.Call) and n.lineno == objet.ligne
                and ctx.imports.resoudre(n.func)[0] == objet.classe):
            options = {kw.arg: kw.value for kw in n.keywords}
            break
    else:
        return False
    vocabulaire = options.get("vocabulary")
    fourni = vocabulaire is not None and not (
        isinstance(vocabulaire, ast.Constant) and vocabulaire.value is None)
    idf = options.get("use_idf")
    sans_idf = isinstance(idf, ast.Constant) and idf.value is False
    if objet.court == "CountVectorizer":
        return fourni
    if objet.court == "TfidfTransformer":
        return sans_idf
    return objet.court == "TfidfVectorizer" and fourni and sans_idf


def _sert_ensuite(lignee, aj, separation):
    """Après la séparation, l'objet transforme encore des données sans avoir été réajusté."""
    for tr in lignee.transformations:
        if tr.objet is not aj.objet or tr.ligne < separation.ligne:
            continue
        if not any(a.objet is aj.objet and aj.ligne < a.ligne <= tr.ligne for a in lignee.ajustements):
            return True
    return False


def _separation(lignee, aj):
    """La séparation qui reçoit des données déjà vues par le vectoriseur, ou None."""
    # la sortie : X = v.fit_transform(docs), ou v.fit(docs) puis X = v.transform(docs)
    sorties = list(aj.sorties)
    for tr in lignee.transformations:
        if tr.objet is aj.objet and tr.ligne >= aj.ligne:
            sorties += tr.sorties
    separation = lignee.separation_suivante(aj.ligne, sorties)
    if separation is not None:
        return separation
    # les documents eux-mêmes
    separation = lignee.separation_suivante(aj.ligne, aj.donnees)
    if separation is None or aj.methode in KERAS or separation.ligne == aj.ligne:
        return separation
    # un CountVectorizer qui ne sert qu'à compter les mots avant la séparation ne fuit pas
    return separation if _sert_ensuite(lignee, aj, separation) else None


class ML007(Regle):
    code = "ML007"
    titre = "Vectoriseur de texte ajusté avant la séparation"

    def verifier(self, ctx):
        lignee = ctx.lignee
        if not lignee.separations:
            return
        deja = set()
        for aj in lignee.ajustements:
            objet = aj.objet
            if objet.catalogue != "T_TXT" or objet.dans_pipeline or aj.ligne in deja:
                continue
            if aj.methode not in SKLEARN | KERAS:
                continue
            if any(v.etiquette in (TRAIN, VAL, TEST) for v in aj.donnees):
                continue  # ajusté après la séparation : correct (ML002 traite TEST)
            separation = _separation(lignee, aj)
            if separation is None or _rien_appris(ctx, objet):
                continue
            deja.add(aj.ligne)

            message = t(ctx.langue, "ML007.message", classe=objet.court,
                        donnees=aj.donnees[0].nom if aj.donnees else "?", methode=aj.methode,
                        lieu=_lieu(ctx, aj.ligne), separation=_lieu(ctx, separation.ligne))
            yield Diagnostic(
                file=ctx.source.chemin,
                line=aj.ligne,
                column=aj.colonne,
                rule=self.code,
                severity="moyenne",
                confidence="haute" if objet.resolu and separation.resolu else "moyenne",
                message=message,
                why=t(ctx.langue, "ML007.why"),
                fix=t(ctx.langue, "ML007.fix_keras" if aj.methode in KERAS else "ML007.fix",
                      methode=aj.methode),
            )