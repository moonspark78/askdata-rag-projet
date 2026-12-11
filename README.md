# AskData - Projet RAG

Agent LLM **100 % local** (Ollama) qui répond en français à des questions sur le catalogue Netflix. Il choisit lui-même entre **calculer** avec pandas (« combien de séries ajoutées en 2020 ? ») et **chercher par le sens** avec du RAG (« trouve-moi des séries sur une évasion de prison »).

## Objectif

Construire de bout en bout un agent LLM, sans framework ni API payante :

- **Prompts** : system prompt avec le schéma du dataset et les règles de réponse
- **Tools** : exécution de code pandas, graphiques, recherche sémantique
- **Boucle agent** : appel de tool, résultat, nouvel appel, réponse finale, avec auto-correction en cas d'erreur de code
- **Évaluation** : jeu de questions avec réponses connues, comparaison de modèles et de configurations

## Stack

- Python 3
- [Ollama](https://ollama.com) : `qwen3:8b`, `llama3.1:8b` (LLM) et `nomic-embed-text` (embeddings)
- pandas, numpy, matplotlib

## Dataset

[Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows) (Kaggle) : environ 8 800 titres, avec `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`.

> Vérifier la licence et la version du dataset sur la page Kaggle avant de publier le projet.

## Structure du projet

```
askdata-rag-projet/
├── data/netflix_titles.csv   # dataset (non versionné)
├── src/
│   ├── data.py               # chargement du CSV
│   ├── tools.py              # tools de l'agent (pandas, plot)
│   ├── agent.py              # boucle agent + system prompt
│   └── rag.py                # indexation + recherche sémantique
├── eval/
│   ├── questions.json        # questions d'évaluation + réponses attendues
│   └── run_eval.py           # script d'évaluation
├── outputs/                  # graphiques et résultats
└── README.md
```

## Installation

```bash
# 1. Ollama + modèles
ollama pull qwen3:8b
ollama pull nomic-embed-text

# 2. Environnement Python
python3 -m venv .venv
source .venv/bin/activate
pip install ollama pandas numpy matplotlib

# 3. Données
# Télécharger netflix_titles.csv depuis Kaggle et le placer dans data/
```

## Utilisation

*(à compléter quand l'agent fonctionne)*

```bash
python -m src.agent
```

## Observations sur les données

*(à remplir après l'exploration)*

- Taille du dataset : … lignes, … colonnes
- Colonnes avec le plus de valeurs manquantes : …
- Colonnes multi-valeurs (séparées par des virgules) : …
- `duration` : texte (« 90 min » ou « 2 Seasons »)
- Anomalies repérées (ex. valeurs inattendues dans `rating`) : …

## Évaluation

*(à compléter)*

Jeu de ≈ 30 questions en 3 familles : structurées (pandas), sémantiques (RAG), hybrides.

| Configuration | Bonnes réponses | Erreurs de code | Bon choix de tool | Étapes moy. | Latence moy. |
|---|---|---|---|---|---|
| qwen3:8b, sans RAG | | | | | |
| qwen3:8b, avec RAG | | | | | |
| llama3.1:8b, sans RAG | | | | | |
| llama3.1:8b, avec RAG | | | | | |

## Enseignements

*(à compléter)*

- Où les petits modèles échouent : …
- Ce qui a le plus amélioré les résultats : …
- Quand le RAG aide, quand il gêne : …

## Pistes d'amélioration

- …