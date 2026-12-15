"""Suivi des données (lignée) : spécification §0.3 et §0.4."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FULL, TRAIN, VAL, TEST = "FULL", "TRAIN", "VAL", "TEST"
NOM_SEPARATION = "sklearn.model_selection.train_test_split"


@dataclass(eq=False)
class Version:
    nom: str
    ligne: int
    parents: List["Version"] = field(default_factory=list)
    etiquette: Optional[str] = None


@dataclass
class Separation:
    ligne: int
    colonne: int
    entrees: List[Version]
    sorties: List[Version]
    resolu: bool  # False : train_test_split non importé


class Lignee:
    def __init__(self, arbre: ast.Module, imports) -> None:
        self.imports = imports
        self.courant: Dict[str, Version] = {}
        self.versions: List[Version] = []
        self.separations: List[Separation] = []
        self._parcourir(arbre.body)
        self._marquer_full()
        self._propager()

    def _parcourir(self, instructions):
        for instr in instructions:
            if isinstance(instr, ast.Assign):
                self._affecter(instr.targets, instr.value, instr.lineno)
            elif isinstance(instr, ast.AnnAssign) and instr.value is not None:
                self._affecter([instr.target], instr.value, instr.lineno)
            elif isinstance(instr, ast.AugAssign):
                self._affecter([instr.target], instr, instr.lineno)
            elif isinstance(instr, ast.For):
                self._affecter([instr.target], instr.iter, instr.lineno)
                self._parcourir(instr.body + instr.orelse)
            elif isinstance(instr, (ast.If, ast.While)):
                self._parcourir(instr.body + instr.orelse)
            elif isinstance(instr, ast.With):
                self._parcourir(instr.body)
            elif isinstance(instr, ast.Try):
                corps = instr.body + instr.orelse + instr.finalbody
                for h in instr.handlers:
                    corps += h.body
                self._parcourir(corps)

    def _lire(self, expr):
        fonctions = {id(n.func) for n in ast.walk(expr) if isinstance(n, ast.Call)}
        lues = []
        for n in ast.walk(expr):
            if not isinstance(n, ast.Name) or id(n) in fonctions:
                continue
            if n.id not in self.courant:
                if n.id in self.imports.noms or hasattr(builtins, n.id):
                    continue
                self._nouvelle(n.id, n.lineno, [])
            v = self.courant[n.id]
            if v not in lues:
                lues.append(v)
        return lues

    def _nouvelle(self, nom, ligne, parents):
        v = Version(nom, ligne, parents)
        self.versions.append(v)
        self.courant[nom] = v
        return v

    def _affecter(self, cibles, valeur, ligne):
        if isinstance(valeur, ast.Call) and self._est_separation(valeur) is not None:
            self._separer(cibles, valeur, ligne)
            return
        parents = self._lire(valeur)
        for cible in cibles:
            self._lier(cible, parents, ligne)

    def _lier(self, cible, parents, ligne):
        if isinstance(cible, ast.Name):
            self._nouvelle(cible.id, ligne, parents)
        elif isinstance(cible, (ast.Tuple, ast.List)):
            for elt in cible.elts:
                self._lier(elt, parents, ligne)
        elif isinstance(cible, ast.Starred):
            self._lier(cible.value, parents, ligne)
        elif isinstance(cible, (ast.Subscript, ast.Attribute)):
            base = cible
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                anciens = self._lire(cible)
                self._nouvelle(base.id, ligne, anciens + [p for p in parents if p not in anciens])

    def _est_separation(self, appel):
        nom, resolu = self.imports.resoudre(appel.func)
        if resolu and nom == NOM_SEPARATION:
            return True
        if not resolu and nom == "train_test_split":
            return False
        return None

    def _separer(self, cibles, appel, ligne):
        arguments = [self._lire(a) for a in appel.args]
        entrees = [v for liste in arguments for v in liste]
        sous_train = any(v.etiquette == TRAIN for v in entrees)
        sorties = []
        cible = cibles[0] if len(cibles) == 1 else None
        if isinstance(cible, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in cible.elts):
            for i, elt in enumerate(cible.elts):
                parents = arguments[i // 2] if i // 2 < len(arguments) else entrees
                v = self._nouvelle(elt.id, ligne, list(parents))
                v.etiquette = TRAIN if i % 2 == 0 else (VAL if sous_train else TEST)
                sorties.append(v)
        else:
            for c in cibles:
                self._lier(c, entrees, ligne)
        self.separations.append(
            Separation(ligne, appel.col_offset + 1, entrees, sorties, self._est_separation(appel))
        )

    def _marquer_full(self):
        a_voir = [v for s in self.separations for v in s.entrees]
        vues = set()
        while a_voir:
            v = a_voir.pop()
            if id(v) in vues:
                continue
            vues.add(id(v))
            if v.etiquette is None:
                v.etiquette = FULL
            a_voir.extend(v.parents)

    def _propager(self):
        for v in self.versions:
            if v.etiquette is not None:
                continue
            etiquettes = {p.etiquette for p in v.parents if p.etiquette is not None}
            if len(etiquettes) == 1:
                v.etiquette = etiquettes.pop()
            elif len(etiquettes) > 1:
                v.etiquette = FULL

    def ancetres(self, v):
        resultat, a_voir, vues = [], [v], set()
        while a_voir:
            x = a_voir.pop()
            if id(x) in vues:
                continue
            vues.add(id(x))
            resultat.append(x)
            a_voir.extend(x.parents)
        return resultat