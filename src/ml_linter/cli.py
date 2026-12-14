from __future__ import annotations
import argparse
import sys
from . import sortie
from .moteur import Options, analyser_fichier, lister_fichiers


def _codes(valeur: str) -> set[str]:
    return {c.strip().upper() for c in valeur.split(",") if c.strip()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ml-linter", description="Détecte les bugs silencieux dans le code ML.")
    p.add_argument("chemins", nargs="+", help="fichiers .py/.ipynb ou dossiers")
    p.add_argument("--lang", choices=["en", "fr"], default="en")
    p.add_argument("--format", choices=["texte", "json"], default="texte")
    p.add_argument("--select", type=_codes, default=set(), help="ex. ML004,ML001")
    p.add_argument("--ignore", type=_codes, default=set())
    p.add_argument("--show-low", action="store_true", help="afficher la confiance basse")
    args = p.parse_args(argv)

    options = Options(select=args.select, ignore=args.ignore, show_low=args.show_low, langue=args.lang)
    tous = []
    for f in lister_fichiers(args.chemins):
        diags, erreurs = analyser_fichier(f, options)
        tous.extend(diags)
        for e in erreurs:
            print(f"{f}: {e}", file=sys.stderr)

    print(sortie.en_json(tous) if args.format == "json" else sortie.texte(tous, args.lang))
    return 1 if tous else 0      # code 1 = problèmes, pour pre-commit et CI


if __name__ == "__main__":
    sys.exit(main())