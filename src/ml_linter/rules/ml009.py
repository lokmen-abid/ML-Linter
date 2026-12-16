"""ML009 – Réglage des hyperparamètres sur le jeu de test (spécification §ML009).

Trois conditions dans une même boucle (for ou compréhension) :
1. un modèle est construit / configuré avec la variable de boucle (Model(k=v), m.set_params(k=v)),
   ou la variable de boucle est elle-même le modèle (for name, m in models.items()) ;
2. il est évalué sur une donnée TEST (m.score(X_test, ...), accuracy_score(y_test, ...)) ;
3. le résultat sert à choisir : if score > best, best_... = ..., ou max / argmax / sorted
   sur la liste ou le dictionnaire rempli dans la boucle.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic
from ..i18n import t
from ..lignee import TEST
from .base import Regle

COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
METHODES_MODELE = {"fit", "score", "predict", "predict_proba", "decision_function"}
CHOIX = {"max", "min", "sorted", "argmax", "argmin", "idxmax", "idxmin",
         "nlargest", "nsmallest", "sort_values", "sort"}
REMPLISSAGE = {"append", "extend", "add", "update", "insert"}


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


def _noms(noeud):
    return {n.id for n in ast.walk(noeud) if isinstance(n, ast.Name)}


def _corps(boucle):
    """Les nœuds à examiner : le corps d'un for, ou l'expression d'une compréhension."""
    if isinstance(boucle, ast.For):
        return boucle.body
    if isinstance(boucle, ast.DictComp):
        return [boucle.key, boucle.value]
    return [boucle.elt]


def _variables(boucle):
    if isinstance(boucle, ast.For):
        return _noms(boucle.target)
    return set().union(*(_noms(g.target) for g in boucle.generators))


def _plis_de_validation(boucle):
    """for tr, te in kf.split(X) : boucle sur les plis, pas un réglage."""
    iterables = [boucle.iter] if isinstance(boucle, ast.For) else [g.iter for g in boucle.generators]
    return any(
        isinstance(i, ast.Call) and isinstance(i.func, ast.Attribute) and i.func.attr == "split"
        for i in iterables
    )


def _hyperparametre(corps, variables):
    """Nom du paramètre réglé ('n_neighbors'), '' si la variable est le modèle, None sinon."""
    modele = False
    for racine in corps:
        for n in ast.walk(racine):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            classe = isinstance(f, ast.Name) and f.id[:1].isupper()
            classe = classe or (isinstance(f, ast.Attribute) and (f.attr[:1].isupper() or f.attr == "set_params"))
            if classe:
                for kw in n.keywords:
                    if kw.arg and _noms(kw.value) & variables:
                        return kw.arg
            if (isinstance(f, ast.Attribute) and f.attr in METHODES_MODELE
                    and isinstance(f.value, ast.Name) and f.value.id in variables):
                modele = True
    return "" if modele else None


def _est_metrique(ctx, appel):
    nom, resolu = ctx.imports.resoudre(appel.func)
    if nom is None:
        return False
    if resolu:
        return nom.startswith("sklearn.metrics.")
    return "." not in nom and (nom.endswith("_score") or nom.endswith("_error") or nom == "log_loss")


def _evaluation_sur_test(ctx, corps):
    """(appel, nom de la donnée TEST) pour le premier score / métrique sur TEST, sinon None."""
    lectures = ctx.lignee.lectures
    for racine in corps:
        for n in ast.walk(racine):
            if not isinstance(n, ast.Call):
                continue
            score = isinstance(n.func, ast.Attribute) and n.func.attr == "score"
            if not (score or _est_metrique(ctx, n)):
                continue
            arguments = list(n.args) + [kw.value for kw in n.keywords]
            sur_test = [
                lectures[id(nom)].nom
                for a in arguments for nom in ast.walk(a)
                if isinstance(nom, ast.Name) and id(nom) in lectures
                and lectures[id(nom)].etiquette == TEST
            ]
            if sur_test:
                # accuracy_score(y_te, m.predict(X_te)) : citer X_te plutôt que y_te
                variables = [nom for nom in sur_test if not nom.lower().startswith("y")]
                return n, (variables or sur_test)[0]
    return None


def _remplis(boucle, parents):
    """Listes / dictionnaires remplis par la boucle (scores.append(...), res[k] = ...)."""
    noms = set()
    if isinstance(boucle, COMPREHENSIONS):
        p = parents.get(id(boucle))
        if isinstance(p, ast.Assign):
            for c in p.targets:
                noms |= _noms(c)
        return noms
    for racine in boucle.body:
        for n in ast.walk(racine):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in REMPLISSAGE and isinstance(n.func.value, ast.Name)):
                noms.add(n.func.value.id)
            elif isinstance(n, (ast.Assign, ast.AugAssign)):
                cibles = n.targets if isinstance(n, ast.Assign) else [n.target]
                for c in cibles:
                    if isinstance(c, ast.Subscript) and isinstance(c.value, ast.Name):
                        noms.add(c.value.id)
    return noms


def _choix_dans_le_corps(boucle):
    """if s > best: ... ou best_k = k dans le corps du for."""
    if not isinstance(boucle, ast.For):
        return False
    for racine in boucle.body:
        for n in ast.walk(racine):
            if isinstance(n, ast.If) and isinstance(n.test, ast.Compare):
                return True
            if isinstance(n, ast.Assign) and any(
                isinstance(c, ast.Name) and c.id.lower().startswith("best") for c in n.targets
            ):
                return True
    return False


def _choix_englobant(boucle, parents):
    """max(m.score(X_te, y_te) for k in ...) : la compréhension est directement dans le choix."""
    p = parents.get(id(boucle))
    if not isinstance(p, ast.Call):
        return False
    f = p.func
    nom = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
    return nom in CHOIX


def _choix_apres(arbre, boucle, remplis):
    """max(scores), np.argmax(scores), sorted(res), pd.Series(scores).idxmax()... après la boucle."""
    if not remplis:
        return False
    for n in ast.walk(arbre):
        if not isinstance(n, ast.Call) or n.lineno < boucle.lineno:
            continue
        f = n.func
        nom = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if nom in CHOIX and _noms(n) & remplis:
            return True
    return False


class ML009(Regle):
    code = "ML009"
    titre = "Réglage des hyperparamètres sur le jeu de test"

    def verifier(self, ctx):
        arbre = ctx.source.arbre
        parents = {}
        for p in ast.walk(arbre):
            for enfant in ast.iter_child_nodes(p):
                parents[id(enfant)] = p
        deja = set()
        for boucle in ast.walk(arbre):
            if not isinstance(boucle, (ast.For,) + COMPREHENSIONS) or _plis_de_validation(boucle):
                continue
            corps = _corps(boucle)
            parametre = _hyperparametre(corps, _variables(boucle))
            if parametre is None:
                continue
            evaluation = _evaluation_sur_test(ctx, corps)
            if evaluation is None:
                continue
            if not (_choix_dans_le_corps(boucle) or _choix_englobant(boucle, parents)
                    or _choix_apres(arbre, boucle, _remplis(boucle, parents))):
                continue  # simple courbe (plt.plot) : pas de choix
            appel, donnees = evaluation
            if appel.lineno in deja:
                continue  # boucles imbriquées : une seule alerte
            deja.add(appel.lineno)
            lieux = dict(boucle=_lieu(ctx, boucle.lineno), donnees=donnees, lieu=_lieu(ctx, appel.lineno))
            if parametre:
                message = t(ctx.langue, "ML009.message", parametre=parametre, **lieux)
            else:
                message = t(ctx.langue, "ML009.message_modele", **lieux)
            yield Diagnostic(
                file=ctx.source.chemin,
                line=appel.lineno,
                column=appel.col_offset + 1,
                rule=self.code,
                severity="moyenne",
                confidence="moyenne",
                message=message,
                why=t(ctx.langue, "ML009.why"),
                fix=t(ctx.langue, "ML009.fix"),
            )