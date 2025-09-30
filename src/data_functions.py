from pathlib import Path
import subprocess
import sys
import zipfile
from typing import Union
from pathlib import Path
import subprocess
import sys
import zipfile
from typing import Union, Dict, List, Tuple

import pandas as pd
from graphviz import Digraph
from IPython.display import display, Image


def ensure_kaggle_cli() -> None:
    """
    Checks if the Kaggle CLI is installed.
    Installs it via pip if it is not found.
    """
    try:
        subprocess.run(
            ["kaggle", "--version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])


def ensure_home_credit_data(target_root: Union[str, Path] = "..") -> Path:
    """
    Ensures the Home Credit Default Risk competition dataset is downloaded
    and extracted into the 'data' folder located in the given target root directory.

    Parameters
    ----------
    target_root : str or Path, optional
        Path to the folder where the 'data' directory should be created.
        Defaults to ".." (one level up from the current working directory).

    Returns
    -------
    Path
        Path object pointing to the 'data' directory containing the dataset files.

    Notes
    -----
    - Requires a valid Kaggle API key in ~/.kaggle/kaggle.json.
    - You must have accepted the competition rules on Kaggle before downloading.
    - If the required CSV files are already present, the function will skip downloading.
    """
    root = Path(target_root).resolve()
    data_dir = root / "data"
    zip_path = data_dir / "home-credit-default-risk.zip"
    required_files = ["application_train.csv", "application_test.csv"]

    if all((data_dir / f).exists() for f in required_files):
        print(f"Data already present at {data_dir}")
        return data_dir

    ensure_kaggle_cli()
    data_dir.mkdir(parents=True, exist_ok=True)

    subprocess.check_call(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            "home-credit-default-risk",
            "-p",
            str(data_dir),
        ]
    )

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)

    print(f"Downloaded and extracted to {data_dir}")
    return data_dir


def home_credit_schema_graph(
    datasets: Dict[str, str],
    relationships: List[Tuple[str, str, str]],
    save_path: str = "../graphs/home_credit_schema.png",
) -> None:
    """
    Create and display the Home Credit dataset schema graph.

    Parameters
    ----------
    datasets : Dict[str, str]
        Dictionary mapping dataset identifiers to their display labels.
    relationships : List[Tuple[str, str, str]]
        List of tuples (source, target, key) representing dataset relationships.
    save_path : str, optional
        Path to save the generated schema graph image. Default is '../graphs/home_credit_schema.png'.

    Returns
    -------
    None
        The function saves the graph to a file and displays it in the notebook.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    dot = Digraph(comment="Home Credit Dataset Schema", format="png")
    dot.attr(rankdir="LR", size="10")

    for key, label in datasets.items():
        dot.node(key, label, shape="box", style="filled", color="lightblue")

    for src, tgt, key in relationships:
        dot.edge(src, tgt, label=key)

    output_path = str(Path(save_path).with_suffix(""))
    dot.render(output_path, cleanup=True)

    display(Image(filename=save_path))

    import pandas as pd


def inspect_table(df: pd.DataFrame, name: str, key_cols=None, n=5):
    print(f"\n{'='*20} {name.upper()} {'='*20}")
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]:,} columns\n")

    print("Preview:")
    display(df.head(n))

    print("\nData types & Non-null counts:")
    print(df.info())

    print("\nMissing values (%):")
    print((df.isnull().mean() * 100).round(2).sort_values(ascending=False).head(10))

    print("\nBasic stats (numeric cols):")
    display(df.describe().T.head(10))

    if key_cols:
        for key in key_cols:
            uniq = df[key].nunique()
            print(f"Unique values in {key}: {uniq:,}")
            if uniq == df.shape[0]:
                print(f"{key} is unique (good primary key)\n")
            else:
                print(f"{key} is NOT unique\n")


def inspect_columns(df: pd.DataFrame, name: str = "df", top_missing: int = 20):
    print(f"\n{'='*16} COLUMNS — {name} {'='*16}\n")

    for i, col in enumerate(df.columns, start=1):
        print(f"{i}. {col}")
    print(f"\nTotal number of columns: {len(df.columns)}")

    prefixes = ["APP_", "PREV_", "POS_", "CCB_", "INS_", "BUREAU_", "BB_"]

    print("\nBlock counts:")
    for p in prefixes:
        cnt = sum(c.startswith(p) for c in df.columns if c != "TARGET")
        print(f"  {p:<8} {cnt}")

    print("\nDtype summary:")
    print(df.drop(columns=["TARGET"], errors="ignore").dtypes.value_counts())

    print(f"\nTop {top_missing} columns by missing value %:")
    missing = (
        df.drop(columns=["TARGET"], errors="ignore").isnull().mean() * 100
    ).sort_values(ascending=False)
    print(missing.head(top_missing))


def prefix_application_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add APP_ prefix to all columns that don't already belong
    to other feature blocks (PREV_, POS_, CCB_, INS_, BUREAU_, BB_).
    """
    block_prefixes = ("PREV_", "POS_", "CCB_", "INS_", "BUREAU_", "BB_")
    renamed = {
        col: f"APP_{col}" for col in df.columns if not col.startswith(block_prefixes)
    }
    return df.rename(columns=renamed)
