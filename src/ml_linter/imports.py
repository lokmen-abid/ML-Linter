from __future__ import annotations
import ast
from typing import Dict, Optional, Tuple


class TableImports:
    def __init__(self, arbre: ast.AST) -> None:
        self.noms: Dict[str, str] = {}
        for n in ast.walk(arbre):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        self.noms[a.asname] = a.name
                    else:
                        racine = a.name.split(".")[0]
                        self.noms[racine] = racine
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                for a in n.names:
                    if a.name != "*":
                        self.noms[a.asname or a.name] = f"{n.module}.{a.name}"

    def resoudre(self, expr: ast.AST) -> Tuple[Optional[str], bool]:
        """(nom complet, résolu). Non importé -> (nom brut, False)."""
        parties = []
        while isinstance(expr, ast.Attribute):
            parties.append(expr.attr)
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return None, False
        parties.append(expr.id)
        parties.reverse()
        base = self.noms.get(parties[0])
        if base is None:
            return ".".join(parties), False
        return ".".join([base] + parties[1:]), True