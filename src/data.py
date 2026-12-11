from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "netflix_titles.csv"


def load_df() -> pd.DataFrame:
    """Charge le catalogue Netflix. Seule la date est convertie : le reste reste brut."""
    df = pd.read_csv(DATA_PATH)
    df["date_added"] = pd.to_datetime(
        df["date_added"].str.strip(), format="%B %d, %Y", errors="coerce"
    )
    return df