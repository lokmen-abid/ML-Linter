from __future__ import annotations
import ast
from typing import Iterator, Optional
from ..diagnostic import Diagnostic
from .base import Regle

SEPARATIONS = {"train_test_split", "ShuffleSplit", "StratifiedShuffleSplit",
               "RepeatedKFold", "RepeatedStratifiedKFold", "GroupShuffleSplit"}
SI_MELANGE = {"KFold", "StratifiedKFold"}
RECHERCHES = {"RandomizedSearchCV", "HalvingRandomSearchCV"}
REECHANTILLONNEURS = {"SMOTE", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "SMOTENC",
                      "KMeansSMOTE", "RandomOverSampler", "RandomUnderSampler",
                      "SMOTEENN", "SMOTETomek"}
POURQUOI = {
    "separation": "Chaque exécution donne une séparation différente : le score peut varier de plusieurs points.",
    "recherche": "Chaque exécution teste d'autres combinaisons : le meilleur réglage et le score changent.",
    "reechantillonnage": "Chaque exécution crée d'autres exemples : le score varie d'une exécution à l'autre.",
}


def _kw(appel: ast.Call, nom: str) -> Optional[ast.keyword]:
    return next((k for k in appel.keywords if k.arg == nom), None)


def _vaut(kw, valeur) -> bool:
    return kw is not None and isinstance(kw.value, ast.Constant) and kw.value.value is valeur


def _ligne_graine_numpy(ctx) -> Optional[int]:
    for instr in ctx.arbre.body:
        if isinstance(instr, ast.Expr) and isinstance(instr.value, ast.Call):
            if ctx.imports.resoudre(instr.value.func)[0] == "numpy.random.seed":
                return instr.lineno
    return None


def _categorie(court: str, appel: ast.Call) -> Optional[str]:
    if court in SEPARATIONS:
        if court == "train_test_split" and _vaut(_kw(appel, "shuffle"), False):
            return None
        return "separation"
    if court in SI_MELANGE:
        return "separation" if _vaut(_kw(appel, "shuffle"), True) else None
    if court in RECHERCHES:
        return "recherche"
    if court in REECHANTILLONNEURS:
        return "reechantillonnage"
    return None


class ML004(Regle):
    code = "ML004"
    titre = "Graine aléatoire absente"

    def verifier(self, ctx) -> Iterator[Diagnostic]:
        graine = _ligne_graine_numpy(ctx)
        for n in ast.walk(ctx.arbre):
            if not isinstance(n, ast.Call):
                continue
            nom, resolu = ctx.imports.resoudre(n.func)
            if nom is None:
                continue
            parties = nom.split(".")
            if resolu and parties[0] not in ("sklearn", "imblearn"):
                continue
            if not resolu and len(parties) != 1:
                continue
            cat = _categorie(parties[-1], n)
            if cat is None or any(k.arg is None for k in n.keywords):   # **params
                continue
            kw = _kw(n, "random_state")
            if kw is not None and not _vaut(kw, None):
                continue
            confiance = "haute" if resolu else "moyenne"
            if graine is not None and graine < n.lineno:
                confiance = "basse"
            detail = "avec random_state=None" if kw else "sans random_state"
            yield Diagnostic(
                fichier=ctx.source.chemin, ligne=n.lineno, colonne=n.col_offset + 1,
                regle=self.code, gravite="basse", confiance=confiance,
                message=f"{parties[-1]} est appelé {detail}.",
                pourquoi=POURQUOI[cat],
                correction="ajouter random_state=42 (ou toute valeur fixe).",
            )