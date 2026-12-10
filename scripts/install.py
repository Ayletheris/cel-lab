"""Instaleaza proiectul si dependintele ML in mediul Python curent."""

from pathlib import Path
import subprocess
import sys


def main():
    """Instaleaza mai intai PyTorch CPU, apoi proiectul cu extra-ul ML."""
    root = Path(__file__).resolve().parents[1]
    pip = [sys.executable, "-m", "pip", "install"]
    subprocess.run(
        [*pip, "torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
        check=True,
    )
    subprocess.run([*pip, "-e", ".[ml]", "pytest"], cwd=root, check=True)


if __name__ == "__main__":
    main()
