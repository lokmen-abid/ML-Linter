"""ML009 – Réglage des hyperparamètres sur le jeu de test (spécification §ML009).

Trois conditions dans une même boucle (for ou compréhension) :
1. un modèle est construit / configuré avec la variable de boucle (Model(k=v), m.set_params(k=v)),
   ou la variable de boucle est elle-même le modèle (for name, m in models.items()) ;
2. il est évalué sur une donnée TEST (m.score(X_test, ...), accuracy_score(y_test, ...)) ;
3. ce score TEST sert à choisir : if score > best (comparaison d'ordre sur le score ou une
   variable qui le porte), best = max(best, score), ou max / argmax / sorted / idxmax sur la
   liste ou le dictionnaire qui reçoit ce score, hors appel de mise en page (set_ylim, plot).

Depuis 0.3.2, un if sans rapport avec le score (if i % 3 == 0) ou un max sur une autre liste
ne suffit plus : les 4 alertes sur les exemples de scikit-learn étaient des faux positifs.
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
ORDRE = (ast.Gt, ast.GtE, ast.Lt, ast.LtE)
# appels qui laissent passer un choix : best = int(np.argmax(scores)), print(max(scores))
NEUTRES = {"print", "int", "float", "round", "str", "list", "tuple", "dict", "abs"}
# GridSearchCV(estimator=est) : le mot-clé désigne le modèle, pas un hyperparamètre
CLES_MODELE = {"estimator", "base_estimator", "estimators", "classifier", "regressor", "model"}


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
                        if kw.arg in CLES_MODELE:
                            modele = True
                        else:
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


def _evaluations_sur_test(ctx, corps):
    """[(appel, nom de la donnée TEST)] pour chaque score / métrique sur TEST, dans l'ordre."""
    trouvees = []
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
                trouvees.append((n, (variables or sur_test)[0]))
    return trouvees


def _porteurs(corps, appels):
    """Noms qui portent le score sur TEST : s = m.score(X_te, y_te), puis t = s * 100, etc."""
    noms = set()
    for _ in range(3):  # propagation simple : s = ... ; t = s ; u = t
        avant = len(noms)
        for racine in corps:
            for n in ast.walk(racine):
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                    if _contient_score(n.value, appels, noms):
                        cibles = n.targets if isinstance(n, ast.Assign) else [n.target]
                        for c in cibles:
                            noms |= {x.id for x in ast.walk(c) if isinstance(x, ast.Name)
                                     and isinstance(x.ctx, ast.Store)}
        if len(noms) == avant:
            break
    return noms


def _contient_score(noeud, appels, porteurs):
    """Le nœud contient un appel de score sur TEST, ou une variable qui en porte un."""
    return any(id(n) in appels or (isinstance(n, ast.Name) and n.id in porteurs) for n in ast.walk(noeud))


def _remplis(boucle, parents, appels, porteurs):
    """Listes / dictionnaires qui reçoivent le score TEST (scores.append(s), res[k] = s)."""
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
                    and n.func.attr in REMPLISSAGE and isinstance(n.func.value, ast.Name)
                    and any(_contient_score(a, appels, porteurs) for a in n.args)):
                noms.add(n.func.value.id)
            elif isinstance(n, (ast.Assign, ast.AugAssign)) and _contient_score(n.value, appels, porteurs):
                cibles = n.targets if isinstance(n, ast.Assign) else [n.target]
                for c in cibles:
                    if isinstance(c, ast.Subscript) and isinstance(c.value, ast.Name):
                        noms.add(c.value.id)
    return noms


def _nom_appel(appel):
    f = appel.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def _choix_dans_le_corps(boucle, appels, porteurs):
    """if s > best: ... ou best = max(best, s) : le score TEST lui-même décide."""
    if not isinstance(boucle, ast.For):
        return False
    for racine in boucle.body:
        for n in ast.walk(racine):
            if (isinstance(n, ast.Compare) and any(isinstance(o, ORDRE) for o in n.ops)
                    and _contient_score(n, appels, porteurs)):
                return True  # if i % 3 == 0, if hasattr(...) : ne comptent plus
            if (isinstance(n, ast.Call) and _nom_appel(n) in CHOIX
                    and any(_contient_score(a, appels, porteurs) for a in n.args)):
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


def _sert_a_afficher(n, parents):
    """np.min(scores) dans ax.set_ylim(...) ou plt.plot(...) : mise en page, pas un choix."""
    p = parents.get(id(n))
    while p is not None and not isinstance(p, ast.stmt):
        if isinstance(p, ast.Call) and n is not p.func and _nom_appel(p) not in CHOIX | NEUTRES:
            return True
        n, p = p, parents.get(id(p))
    return False


def _choix_apres(arbre, boucle, remplis, parents):
    """max(scores), np.argmax(scores), sorted(res), pd.Series(scores).idxmax()... après la boucle."""
    if not remplis:
        return False
    fin = getattr(boucle, "end_lineno", boucle.lineno)
    for n in ast.walk(arbre):
        if not isinstance(n, ast.Call) or n.lineno < boucle.lineno or _nom_appel(n) not in CHOIX:
            continue
        if isinstance(boucle, ast.For) and n.lineno <= fin:
            continue  # dans le corps : traité par _choix_dans_le_corps
        arguments = list(n.args) + [kw.value for kw in n.keywords]
        if isinstance(n.func, ast.Attribute):
            arguments.append(n.func.value)  # pd.Series(scores).idxmax(), res.sort_values()
        if any(_noms(a) & remplis for a in arguments) and not _sert_a_afficher(n, parents):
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
            evaluations = _evaluations_sur_test(ctx, corps)
            if not evaluations:
                continue
            appel, donnees = evaluations[0]
            appels = {id(a) for a, _ in evaluations}
            porteurs = _porteurs(corps, appels)
            if not (_choix_dans_le_corps(boucle, appels, porteurs) or _choix_englobant(boucle, parents)
                    or _choix_apres(arbre, boucle, _remplis(boucle, parents, appels, porteurs), parents)):
                continue  # simple courbe (plt.plot), if sans rapport avec le score : pas de choix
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