"""Lecture des fichiers .py et .ipynb et construction d'un AST unique."""
from __future__ import annotations

import ast, io, json, re, tokenize, warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_NOQA = re.compile(r"#\s*noqa(?::\s*(?P<codes>[A-Z]+[0-9]+[A-Z]?(?:\s*,\s*[A-Z]+[0-9]+[A-Z]?)*))?", re.I)
TOUTES = "*"


@dataclass
class Source:
    chemin: str
    arbre: ast.Module
    positions: Dict[int, Tuple[int, int]] = field(default_factory=dict)  # ligne -> (cellule, ligne)
    noqa: Dict[int, Set[str]] = field(default_factory=dict)              # ligne -> codes ignorés
    erreurs: List[str] = field(default_factory=list)

    def localiser(self, ligne: int) -> Tuple[Optional[int], int]:
        return self.positions.get(ligne, (None, ligne))

    def est_ignore(self, ligne: int, regle: str) -> bool:
        codes = self.noqa.get(ligne)
        if not codes:
            return False
        return TOUTES in codes or any(regle.startswith(c) for c in codes)


def _lire_noqa(code: str, decalage: int, cible: Dict[int, Set[str]]) -> None:
    try:
        jetons = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError):
        return
    for j in jetons:
        if j.type == tokenize.COMMENT and (m := _NOQA.search(j.string)):
            codes = m.group("codes")
            valeurs = {c.strip().upper() for c in codes.split(",")} if codes else {TOUTES}
            cible.setdefault(j.start[0] + decalage, set()).update(valeurs)


def _neutraliser_magies(code: str) -> str:
    """Remplace %, ! par des lignes vides sans changer la numérotation."""
    return "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in code.splitlines())


def charger_py(chemin: Path) -> Source:
    code = chemin.read_text(encoding="utf-8")
    src = Source(str(chemin), ast.Module(body=[], type_ignores=[]))
    try:
        src.arbre = ast.parse(code, str(chemin))
    except SyntaxError as e:
        src.erreurs.append(f"erreur de syntaxe ligne {e.lineno} : {e.msg}")
        return src
    _lire_noqa(code, 0, src.noqa)
    return src


def charger_ipynb(chemin: Path) -> Source:
    src = Source(str(chemin), ast.Module(body=[], type_ignores=[]))
    try:
        nb = json.loads(chemin.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        src.erreurs.append(f"notebook illisible : {e}")
        return src
    decalage = 0
    for num, cellule in enumerate(nb.get("cells", []), start=1):
        if cellule.get("cell_type") != "code":
            continue
        texte = cellule.get("source", "")
        code = _neutraliser_magies("".join(texte) if isinstance(texte, list) else texte)
        nb_lignes = code.count("\n") + 1
        try:
            arbre = _parser(code)
        except SyntaxError as e:
            src.erreurs.append(f"cellule {num} ignorée, ligne {e.lineno} : {e.msg}")
            decalage += nb_lignes
            continue
        ast.increment_lineno(arbre, decalage)
        src.arbre.body.extend(arbre.body)
        for i in range(1, nb_lignes + 1):
            src.positions[decalage + i] = (num, i)
        _lire_noqa(code, decalage, src.noqa)
        decalage += nb_lignes
    return src


def charger_py(chemin: Path) -> Source:
    src = Source(str(chemin), ast.Module(body=[], type_ignores=[]))
    try:
        code = chemin.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as e:
        src.erreurs.append(f"fichier illisible : {e}")
        return src
    try:
        src.arbre = ast.parse(code, str(chemin))
    except SyntaxError as e:
        src.erreurs.append(f"erreur de syntaxe ligne {e.lineno} : {e.msg}")
        return src
    _lire_noqa(code, 0, src.noqa)
    return src

def charger(chemin: Path) -> Source:
    return charger_ipynb(chemin) if chemin.suffix == ".ipynb" else charger_py(chemin)


def _parser(code: str, nom: str = "<cellule>") -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(code, filename=nom)