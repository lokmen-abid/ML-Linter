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
        "ML001.message": "{classe} is fitted on {donnees} with {methode}() ({lieu}) before train_test_split ({separation}).",
        "ML001.message_pandas": "{stat} is computed on the full data ({lieu}) before train_test_split ({separation}).",
        "ML001.ligne": "line {ligne}",
        "ML001.cellule": "cell {cellule}, line {ligne}",
        "ML001.why_stat": "Test-set statistics influence training: the score is slightly optimistic.",
        "ML001.why_sup": "The target of test rows leaks into the features: the score can be heavily inflated.",
        "ML001.fix": "split first, then fit on the training set only, or use a Pipeline.",
        "ML005.message": "{classe} selects features using the full data {donnees} ({lieu}) before train_test_split ({separation}).",
        "ML005.message_colonnes": "Columns are chosen from {calcul} on the full data ({lieu}) before train_test_split ({separation}).",
        "ML005.why": "Features are chosen by looking at the test set: on pure noise, accuracy can jump from 0.5 to 0.8.",
        "ML005.fix": "select features after the split, on the training set only, or inside a Pipeline.",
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
        "ML001.message": "{classe} est ajusté sur {donnees} avec {methode}() ({lieu}) avant train_test_split ({separation}).",
        "ML001.message_pandas": "{stat} est calculé sur toutes les données ({lieu}) avant train_test_split ({separation}).",
        "ML001.ligne": "ligne {ligne}",
        "ML001.cellule": "cellule {cellule}, ligne {ligne}",
        "ML001.why_stat": "Les statistiques du jeu de test influencent l'entraînement : le score est un peu optimiste.",
        "ML001.why_sup": "La cible des lignes de test fuit dans les variables : le score peut être fortement gonflé.",
        "ML001.fix": "séparer d'abord, puis ajuster sur le jeu d'entraînement seulement, ou utiliser un Pipeline.",
        "ML005.message": "{classe} choisit les variables avec toutes les données {donnees} ({lieu}) avant train_test_split ({separation}).",
        "ML005.message_colonnes": "Les colonnes sont choisies à partir de {calcul} sur toutes les données ({lieu}) avant train_test_split ({separation}).",
        "ML005.why": "Les variables sont choisies en regardant le jeu de test : sur des données sans signal, le score peut passer de 0,5 à 0,8.",
        "ML005.fix": "sélectionner après la séparation, sur le jeu d'entraînement seulement, ou dans un Pipeline.",
    },
}


def t(langue: str, cle: str, **valeurs) -> str:
    texte = TEXTES.get(langue, TEXTES["en"]).get(cle) or TEXTES["en"][cle]
    return texte.format(**valeurs)