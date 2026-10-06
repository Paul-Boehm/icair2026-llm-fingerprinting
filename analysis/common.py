import ast
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "generation" / "output" / "sequences_df.csv"
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["seq"] = df["sequence"].apply(lambda s: [int(x) for x in ast.literal_eval(s)])
    return df
