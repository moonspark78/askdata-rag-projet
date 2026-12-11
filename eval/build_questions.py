"""Génère eval/questions.json avec les réponses exactes calculées via pandas."""

import json
from pathlib import Path

from src.data import load_df

EVAL_DIR = Path(__file__).resolve().parent


def main() -> None:
    df = load_df()

    total_titles = int(len(df))
    n_movies = int((df["type"] == "Movie").sum())
    n_shows = int((df["type"] == "TV Show").sum())
    n_2020 = int((df["release_year"] == 2020).sum())
    oldest_year = int(df["release_year"].min())

    top_director = (
        df["director"].dropna().str.split(", ").explode().value_counts().idxmax()
    )
    top_country = (
        df["country"].dropna().str.split(", ").explode().value_counts().idxmax()
    )
    france_count = int(
        df["country"]
        .dropna()
        .str.split(", ")
        .apply(lambda lst: "France" in lst)
        .sum()
    )
    top_genre = (
        df["listed_in"].dropna().str.split(", ").explode().value_counts().idxmax()
    )
    top_tv_genre = (
        df[df["type"] == "TV Show"]["listed_in"]
        .dropna()
        .str.split(", ")
        .explode()
        .value_counts()
        .idxmax()
    )
    top_rating = str(df["rating"].value_counts().idxmax())
    rating_anomalies = int(df["rating"].str.contains("min", na=False).sum())
    movies_no_director = int(df[df["type"] == "Movie"]["director"].isna().sum())

    movie_durations = (
        df[df["type"] == "Movie"]["duration"]
        .dropna()
        .str.extract(r"(\d+)")[0]
        .astype(float)
    )
    avg_movie_min = round(float(movie_durations.mean()), 1)

    one_season_shows = int(
        ((df["type"] == "TV Show") & (df["duration"] == "1 Season")).sum()
    )
    top_added_year = int(df["date_added"].dropna().dt.year.value_counts().idxmax())

    questions = [
        {
            "id": 1,
            "category": "simple",
            "question": "Combien de titres au total contient le catalogue Netflix ?",
            "expected": str(total_titles),
            "keywords": [str(total_titles)],
        },
        {
            "id": 2,
            "category": "simple",
            "question": "Combien y a-t-il de films (Movie) et combien de séries (TV Show) ?",
            "expected": f"{n_movies} films, {n_shows} séries",
            "keywords": [str(n_movies), str(n_shows)],
        },
        {
            "id": 3,
            "category": "simple",
            "question": "Combien de titres sont sortis en 2020 (release_year) ?",
            "expected": str(n_2020),
            "keywords": [str(n_2020)],
        },
        {
            "id": 4,
            "category": "simple",
            "question": "Quelle est l'année de sortie du titre le plus ancien du catalogue ?",
            "expected": str(oldest_year),
            "keywords": [str(oldest_year)],
        },
        {
            "id": 5,
            "category": "multi_valeurs",
            "question": "Quel réalisateur a réalisé le plus de titres sur Netflix ?",
            "expected": top_director,
            "keywords": [top_director],
        },
        {
            "id": 6,
            "category": "multi_valeurs",
            "question": "Quel pays produit le plus de contenus sur Netflix ?",
            "expected": top_country,
            "keywords": [top_country],
        },
        {
            "id": 7,
            "category": "multi_valeurs",
            "question": "Combien de titres ont la France parmi leurs pays de production ?",
            "expected": str(france_count),
            "keywords": [str(france_count)],
        },
        {
            "id": 8,
            "category": "multi_valeurs",
            "question": "Quel est le genre individuel le plus fréquent sur l'ensemble du catalogue ?",
            "expected": top_genre,
            "keywords": [top_genre],
        },
        {
            "id": 9,
            "category": "multi_valeurs",
            "question": "Quel est le genre individuel le plus fréquent uniquement parmi les séries (TV Show) ?",
            "expected": top_tv_genre,
            "keywords": [top_tv_genre],
        },
        {
            "id": 10,
            "category": "simple",
            "question": "Quelle est la classification (rating) la plus fréquente sur Netflix ?",
            "expected": top_rating,
            "keywords": [top_rating],
        },
        {
            "id": 11,
            "category": "piege",
            "question": "Combien de lignes ont par erreur une durée en minutes dans la colonne rating ?",
            "expected": str(rating_anomalies),
            "keywords": [str(rating_anomalies)],
        },
        {
            "id": 12,
            "category": "manquants",
            "question": "Combien de films (Movie) n'ont pas de réalisateur renseigné ?",
            "expected": str(movies_no_director),
            "keywords": [str(movies_no_director)],
        },
        {
            "id": 13,
            "category": "parsing",
            "question": "Quelle est la durée moyenne des films en minutes (arrondie à 1 décimale) ?",
            "expected": str(avg_movie_min),
            "keywords": [str(int(avg_movie_min))],
        },
        {
            "id": 14,
            "category": "parsing",
            "question": "Combien de séries (TV Show) n'ont qu'une seule saison (1 Season) ?",
            "expected": str(one_season_shows),
            "keywords": [str(one_season_shows)],
        },
        {
            "id": 15,
            "category": "date",
            "question": "En quelle année Netflix a-t-il ajouté le plus de titres à son catalogue (date_added) ?",
            "expected": str(top_added_year),
            "keywords": [str(top_added_year)],
        },
    ]

    out_path = EVAL_DIR / "questions.json"
    out_path.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(questions)} questions générées dans {out_path}")


if __name__ == "__main__":
    main()