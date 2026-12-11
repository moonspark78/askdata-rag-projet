import json
import re
import time
from typing import Any

import ollama

from src.tools import describe_columns, plot, run_pandas

DEFAULT_MODEL = "qwen3:4b-instruct"
MAX_STEPS = 6

SYSTEM_PROMPT = """Tu es AskData, un analyste de données expert qui interroge le catalogue Netflix (8 807 titres, années de sortie de 1925 à 2021).
Réponds toujours en français, de manière claire, concise et précise.

Règles strictes sur les données et les outils :
1. Ne devine jamais un chiffre : utilise toujours `run_pandas` pour calculer.
2. Si l'utilisateur demande un graphique, une courbe ou un diagramme, tu DOIS obligatoirement appeler le tool `plot` pour sauvegarder l'image (ne réponds jamais uniquement avec du texte).
3. Schéma du DataFrame `df` déjà chargé :
   - show_id (str), type ('Movie' ou 'TV Show'), title (str), director (str, 2634 NaN),
     cast (str, 825 NaN), country (str, 831 NaN), date_added (datetime64, 10 NaN),
     release_year (int64, 1925-2021), rating (str, 4 NaN), duration (str, 3 NaN),
     listed_in (str), description (str).
4. Pièges connus du dataset à gérer dans ton code pandas :
   - Colonnes multi-valeurs séparées strictement par `, ` (jamais `|`) : `director`, `cast`, `country`, `listed_in`. Utilise `.dropna().str.split(', ').explode()` avant de compter.
   - `duration` est du texte ('90 min' pour un film, '2 Seasons' pour une série). Extrais les nombres avec `.str.extract(r'(\\d+)')` si nécessaire.
   - 3 lignes ont une durée ('74 min', '84 min', '66 min') par erreur dans `rating`.
5. Chaque appel à `run_pandas` ou `plot` repart d'une copie fraîche de `df` : écris un code Python concis (sans commentaires `#`) et termine par une expression ou un `print()`.
6. Si un tool renvoie une erreur, analyse le message et corrige ton code au tour suivant.
"""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "describe_columns",
            "description": "Renvoie la liste des colonnes du dataset Netflix, leurs types, le nombre de valeurs manquantes et 3 lignes d'exemple.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pandas",
            "description": "Exécute du code Python/pandas sur le DataFrame `df` et renvoie le résultat affiché ou la valeur de la dernière expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Code Python valide utilisant `df`, `pd` ou `np`. Doit afficher un résultat ou se terminer par une expression.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot",
            "description": "Génère un graphique matplotlib à partir de `df` et le sauvegarde en PNG dans outputs/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Code matplotlib utilisant `df`, `pd`, `np` et `plt`.",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Nom optionnel du fichier PNG (ex: 'top_genres.png').",
                    },
                },
                "required": ["code"],
            },
        },
    },
]


def _execute_tool(name: str, args: dict[str, Any]) -> str:
    if name == "describe_columns":
        return describe_columns()
    if name == "run_pandas":
        return run_pandas(args.get("code", ""))
    if name == "plot":
        return plot(args.get("code", ""), args.get("filename") or "plot.png")
    return f"Erreur : tool inconnu '{name}'"


def _clean_response(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def run_agent(
    question: str,
    model: str = DEFAULT_MODEL,
    max_steps: int = MAX_STEPS,
    verbose: bool = True,
) -> dict[str, Any]:
    """Exécute la boucle agent pour une question et retourne la réponse + les métriques."""
    start_time = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    steps = 0
    code_errors = 0
    tools_used: list[str] = []

    for step in range(1, max_steps + 1):
        steps = step
        response = ollama.chat(model=model, messages=messages, tools=TOOLS_SCHEMA)
        msg = response.message
        messages.append(msg)

        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            answer = _clean_response(msg.content or "")
            return {
                "question": question,
                "answer": answer,
                "steps": steps,
                "code_errors": code_errors,
                "tools_used": tools_used,
                "duration_sec": round(time.perf_counter() - start_time, 2),
            }

        for tc in tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})

            tools_used.append(fn_name)
            if verbose:
                preview = args.get("code", "") if args else ""
                print(f"\n[Étape {step}] Tool -> {fn_name}")
                if preview:
                    print(f"Code :\n{preview}")

            result = _execute_tool(fn_name, args)
            if result.startswith("Erreur"):
                code_errors += 1

            if verbose:
                print(f"Résultat -> {result}")

            messages.append(
                {
                    "role": "tool",
                    "content": str(result),
                }
            )

    return {
        "question": question,
        "answer": "Limite d'étapes atteinte sans réponse finale.",
        "steps": steps,
        "code_errors": code_errors,
        "tools_used": tools_used,
        "duration_sec": round(time.perf_counter() - start_time, 2),
    }


def main() -> None:
    print(f"AskData prêt (modèle : {DEFAULT_MODEL}). Tape 'exit' pour quitter.\n")
    while True:
        try:
            question = input("Question > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        res = run_agent(question)
        print(f"\nRéponse ({res['duration_sec']}s, {res['steps']} étape(s)) :\n{res['answer']}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()