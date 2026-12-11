"""Évalue l'agent sur eval/questions.json et enregistre les métriques dans outputs/."""

import argparse
import csv
import json
import re
from pathlib import Path

from src.agent import DEFAULT_MODEL, run_agent

ROOT_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.json"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def _normalize(text: str) -> str:
    compact_nums = re.sub(r"(?<=\d)[\s,\u202f](?=\d)", "", text)
    return compact_nums.lower()


def _is_correct(answer: str, keywords: list[str]) -> bool:
    norm_ans = _normalize(answer)
    return all(_normalize(kw) in norm_ans for kw in keywords)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Nom du modèle Ollama")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    results = []

    print(f"Évaluation de {args.model} sur {len(questions)} questions...\n")
    for q in questions:
        res = run_agent(q["question"], model=args.model, verbose=False)
        ok = _is_correct(res["answer"], q["keywords"])
        status = "OK" if ok else "KO"
        print(
            f"[{status}] Q{q['id']:02d} ({q['category']}) | "
            f"{res['steps']} étapes | {res['code_errors']} err | {res['duration_sec']}s"
        )
        if not ok:
            print(f"   Attendu : {q['expected']} | Réponse : {res['answer'][:120]}...")

        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected": q["expected"],
                "answer": res["answer"],
                "correct": ok,
                "steps": res["steps"],
                "code_errors": res["code_errors"],
                "duration_sec": res["duration_sec"],
            }
        )

    total = len(results)
    passed = sum(r["correct"] for r in results)
    avg_steps = round(sum(r["steps"] for r in results) / total, 2)
    avg_sec = round(sum(r["duration_sec"] for r in results) / total, 2)
    total_err = sum(r["code_errors"] for r in results)

    print("\n" + "=" * 60)
    print(f"Modèle        : {args.model}")
    print(f"Score         : {passed}/{total} ({round(100 * passed / total, 1)} %)")
    print(f"Erreurs code  : {total_err}")
    print(f"Étapes moy.   : {avg_steps}")
    print(f"Latence moy.  : {avg_sec}s")
    print("=" * 60)

    safe_model = args.model.replace(":", "_")
    out_csv = OUTPUTS_DIR / f"eval_sans_rag_{safe_model}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Détails sauvegardés dans {out_csv.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()