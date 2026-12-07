import argparse
from pathlib import Path
from urllib.request import urlretrieve

ZENODO_URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ulb"], required=True)
    args = p.parse_args()
    out = Path("data/raw/creditcard.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"Already exists: {out}")
        return
    print("Downloading ULB 2013 dataset (~151 MB) from Zenodo...")
    urlretrieve(ZENODO_URL, out)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")
    print("Verify the file opens and contains Time, V1..V28, Amount, Class.")
if __name__ == "__main__":
    main()
