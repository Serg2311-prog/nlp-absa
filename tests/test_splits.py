"""Split integrity tests on a tiny synthetic frame."""

import pandas as pd

from src.data_loader import prepare_dataframe
from src.validation import make_splits


def _tiny_df(n: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "text": f"отзыв номер {i} про еду и сервис" if i % 3 else f"уникальный текст {i}",
                "general": 8 if i % 2 else 7,
                "food": (i % 11),
                "interior": 0 if i % 4 else 6,
                "service": 5 if i % 5 else 0,
            }
        )
    return prepare_dataframe(pd.DataFrame(rows))


def test_no_hash_leakage_across_splits():
    df = _tiny_df()
    splits = make_splits(df, save=False)
    sets = {
        name: set(df.loc[df["review_id"].isin(ids), "text_hash"])
        for name, ids in splits.items()
    }
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
