"""Download the full Tox21 dataset (MoleculeNet version, ~7.8k molecules, 12 assays).

    python -m src.download_tox21

If the download is blocked, get tox21.csv.gz manually from the MoleculeNet / DeepChem
datasets page and place it in data/tox21/ (any file named tox21.csv or tox21.csv.gz works).
The bundled 500-molecule sample is only for testing the pipeline: do not report its numbers.
"""
import urllib.request
from .config import DATA

URLS = ["https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz",
        "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/tox21.csv.gz"]


def main():
    out = DATA / "tox21" / "tox21.csv.gz"
    for url in URLS:
        try:
            print("trying", url)
            urllib.request.urlretrieve(url, out)
            print("saved", out)
            return
        except Exception as e:
            print("  failed:", e)
    print("\nAll downloads failed. Download tox21.csv.gz manually and place it in data/tox21/")


if __name__ == "__main__":
    main()
