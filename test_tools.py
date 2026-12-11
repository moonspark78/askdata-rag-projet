"""Teste les tools à la main, sans LLM. À lancer depuis la racine : python test_tools.py"""

from src.tools import describe_columns, plot, run_pandas


def show(title: str, result: str) -> None:
    print(f"\n=== {title} ===")
    print(result)


show("describe_columns", describe_columns())

show("Expression finale (sans print)", run_pandas("df['type'].value_counts()"))

show("Avec print", run_pandas("print(df.shape)"))

show(
    "Réalisateurs les plus fréquents (valeurs multiples + manquants)",
    run_pandas("df['director'].dropna().str.split(', ').explode().value_counts().head(5)"),
)

show("Erreur attendue : colonne inexistante", run_pandas("df['colonne_inexistante']"))

show("Erreur attendue : import interdit", run_pandas("import os\nos.listdir('.')"))

show("Rien affiché", run_pandas("x = 1 + 1"))

show(
    "Graphique",
    plot(
        "df['release_year'].value_counts().sort_index().plot(kind='line')\n"
        "plt.title('Titres par année de sortie')",
        "titres_par_annee.png",
    ),
)

show("Erreur attendue : graphique sans figure", plot("x = 1"))