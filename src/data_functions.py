from pathlib import Path
import subprocess
import sys
import zipfile
from typing import Union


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

    _ensure_kaggle_cli()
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
