LANGUES = ("en", "fr")

TEXTES = {
    "en": {
        "ML004.message": "{nom} is called {detail}.",
        "ML004.sans": "without random_state",
        "ML004.none": "with random_state=None",
        "ML004.separation": "Each run gives a different split: the score can vary by several points.",
        "ML004.recherche": "Each run tries other combinations: the best setting and the score change.",
        "ML004.reechantillonnage": "Each run creates other samples: the score varies between runs.",
        "ML004.correction": "add random_state=42 (or any fixed value).",
        "sortie.gravite": "severity", "sortie.confiance": "confidence",
        "sortie.correction": "Fix:", "sortie.total": "{n} problem(s) found.",
        "haute": "high", "moyenne": "medium", "basse": "low",
    },
    "fr": {
        "ML004.message": "{nom} est appelé {detail}.",
        "ML004.sans": "sans random_state",
        "ML004.none": "avec random_state=None",
        "ML004.separation": "Chaque exécution donne une séparation différente : le score peut varier de plusieurs points.",
        "ML004.recherche": "Chaque exécution teste d'autres combinaisons : le meilleur réglage et le score changent.",
        "ML004.reechantillonnage": "Chaque exécution crée d'autres exemples : le score varie d'une exécution à l'autre.",
        "ML004.correction": "ajouter random_state=42 (ou toute valeur fixe).",
        "sortie.gravite": "gravité", "sortie.confiance": "confiance",
        "sortie.correction": "Correction :", "sortie.total": "{n} problème(s) trouvé(s).",
        "haute": "haute", "moyenne": "moyenne", "basse": "basse",
    },
}


def t(langue: str, cle: str, **valeurs) -> str:
    texte = TEXTES.get(langue, TEXTES["en"]).get(cle) or TEXTES["en"][cle]
    return texte.format(**valeurs)