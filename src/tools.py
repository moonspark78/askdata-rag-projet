"""Tools de l'agent : description du schéma, code pandas, graphiques.

Chaque tool prend du texte en entrée et renvoie TOUJOURS du texte (jamais d'exception),
pour que l'agent puisse lire l'erreur et se corriger.

Attention : ce n'est pas un vrai sandbox. Les builtins et les imports sont limités pour
éviter les bêtises d'un petit modèle, pas pour résister à une attaque. À n'utiliser
qu'en local, avec tes propres données.
"""

import ast
import builtins
import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on sauvegarde les figures dans un fichier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_df

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

MAX_OUTPUT_CHARS = 3000

# Le DataFrame de référence est chargé une seule fois.
# Chaque appel de tool travaille sur une copie : l'agent ne peut pas l'abîmer.
_DF = load_df()

# --- Environnement d'exécution restreint ---------------------------------------------

ALLOWED_MODULES = {"pandas", "numpy", "re", "math", "collections", "datetime", "matplotlib"}

_SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
    "format", "frozenset", "int", "isinstance", "iter", "len", "list", "map", "max",
    "min", "next", "pow", "print", "range", "repr", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip",
    "Exception", "KeyError", "ValueError", "TypeError", "IndexError",
]


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"Import interdit : {name}")
    return __import__(name, globals, locals, fromlist, level)


def _make_env() -> dict:
    safe_builtins = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _safe_import
    return {"__builtins__": safe_builtins, "df": _DF.copy(), "pd": pd, "np": np}


def _normalize_code(code: str) -> str:
    """Corrige les retours à la ligne double-échappés (\\n) et balises markdown éventuelles."""
    code = code.strip()
    if code.startswith("```"):
        lines = code.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines).strip()
    if "\n" not in code and "\\n" in code:
        code = code.replace("\\n", "\n").replace("\\t", "\t")
    return code.strip()


def _exec_and_capture(code: str, env: dict) -> None:
    """Exécute le code. Si la dernière ligne est une expression, affiche sa valeur
    (comme dans un notebook), pour que l'agent n'ait pas besoin de print()."""
    code = _normalize_code(code)
    tree = ast.parse(code)
    last_expr = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)
    exec(compile(tree, "<agent>", "exec"), env)
    if last_expr is not None:
        value = eval(compile(last_expr, "<agent>", "eval"), env)
        if value is not None:
            print(value)


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [sortie tronquée]"


# --- Tool 1 : schéma ------------------------------------------------------------------


def describe_columns() -> str:
    """Renvoie les colonnes, leurs types, les valeurs manquantes et 3 lignes d'exemple."""
    lines = [f"{len(_DF)} lignes, {_DF.shape[1]} colonnes", ""]
    for col in _DF.columns:
        n_missing = int(_DF[col].isna().sum())
        lines.append(f"- {col} ({_DF[col].dtype}) : {n_missing} valeurs manquantes")
    sample = _DF.head(3).astype(str).apply(lambda s: s.str.slice(0, 60))
    lines += ["", "Exemples (3 premières lignes, texte tronqué) :", sample.to_string()]
    return _truncate("\n".join(lines))


# --- Tool 2 : code pandas -------------------------------------------------------------


def run_pandas(code: str) -> str:
    """Exécute du code pandas sur `df` et renvoie ce qui a été affiché, ou l'erreur."""
    env = _make_env()
    stdout = io.StringIO()
    try:
        with pd.option_context(
            "display.max_rows", 50,
            "display.max_columns", 20,
            "display.width", 200,
            "display.max_colwidth", 80,
        ):
            with contextlib.redirect_stdout(stdout):
                _exec_and_capture(code, env)
    except Exception as e:
        return f"Erreur ({type(e).__name__}) : {e}"
    output = stdout.getvalue().strip()
    if not output:
        return "Le code s'est exécuté sans rien afficher. Utilise print() ou termine par une expression."
    return _truncate(output)


# --- Tool 3 : graphiques --------------------------------------------------------------


def plot(code: str, filename: str | None = "plot.png") -> str:
    """Exécute du code matplotlib/pandas (plt et df disponibles) et sauvegarde la figure."""
    env = _make_env()
    env["plt"] = plt
    plt.close("all")
    orig_show, orig_close, orig_savefig = plt.show, plt.close, plt.savefig
    plt.show = lambda *a, **kw: None
    plt.close = lambda *a, **kw: None
    plt.savefig = lambda *a, **kw: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _exec_and_capture(code, env)
        if not plt.get_fignums():
            return "Erreur : le code n'a produit aucune figure."
        name = Path(filename or "plot.png").name  # pas de chemin : on reste dans outputs/
        if not name.endswith(".png"):
            name += ".png"
        orig_savefig(OUTPUTS_DIR / name, dpi=150, bbox_inches="tight")
        return f"Graphique sauvegardé : outputs/{name}"
    except Exception as e:
        return f"Erreur ({type(e).__name__}) : {e}"
    finally:
        plt.show, plt.close, plt.savefig = orig_show, orig_close, orig_savefig
        plt.close("all")