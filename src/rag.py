"""Indexation vectorielle et recherche sémantique (RAG) sur le catalogue Netflix."""

from pathlib import Path

import numpy as np
import ollama

from src.data import load_df

ROOT_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_PATH = ROOT_DIR / "data" / "embeddings.npy"
EMBED_MODEL = "nomic-embed-text"

_DF = load_df()
_INDEX: np.ndarray | None = None


def _build_texts() -> list[str]:
    """Construit un texte riche par titre pour l'embedding."""
    texts = []
    for row in _DF.itertuples(index=False):
        country = row.country if isinstance(row.country, str) else "Inconnu"
        texts.append(
            f"Titre: {row.title} ({row.type}, {row.release_year}) | "
            f"Pays: {country} | Genres: {row.listed_in} | "
            f"Synopsis: {row.description}"
        )
    return texts


def _embed_batch(texts: list[str]) -> np.ndarray:
    res = ollama.embed(model=EMBED_MODEL, input=texts)
    embs = getattr(res, "embeddings", None) or res["embeddings"]
    arr = np.asarray(embs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def build_index(force: bool = False, batch_size: int = 128) -> np.ndarray:
    """Calcule et sauvegarde les embeddings normalisés de tout le catalogue."""
    global _INDEX
    if EMBEDDINGS_PATH.exists() and not force:
        _INDEX = np.load(EMBEDDINGS_PATH)
        return _INDEX

    texts = _build_texts()
    total = len(texts)
    print(f"Indexation RAG de {total} titres avec {EMBED_MODEL}...")
    chunks = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        chunks.append(_embed_batch(texts[start:end]))
        if end % 1280 == 0 or end == total:
            print(f"  {end}/{total} titres indexés")

    matrix = np.vstack(chunks)
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, matrix)
    _INDEX = matrix
    print(f"Index sauvegardé dans {EMBEDDINGS_PATH.relative_to(ROOT_DIR)}")
    return matrix


def semantic_search(query: str, k: int = 5) -> str:
    """Recherche les k titres les plus proches sémantiquement de la requête."""
    index = _INDEX if _INDEX is not None else build_index(force=False)
    k = max(1, min(int(k), 15))

    q_vec = _embed_batch([query])[0]
    scores = index @ q_vec
    top_idx = np.argsort(scores)[::-1][:k]

    lines = [f"Top {k} résultats sémantiques pour « {query} » :"]
    for rank, idx in enumerate(top_idx, start=1):
        row = _DF.iloc[int(idx)]
        score = float(scores[idx])
        country = row["country"] if isinstance(row["country"], str) else "Inconnu"
        lines.append(
            f"{rank}. [{row['type']}] {row['title']} ({row['release_year']}) "
            f"- Pays: {country} | Genres: {row['listed_in']} | Score: {score:.3f}\n"
            f"   Synopsis: {row['description']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    build_index(force=False)
    print("\nTest de recherche sémantique :")
    print(semantic_search("évasion de prison", k=5))