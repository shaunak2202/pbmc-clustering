"""Find the three files of a 10x matrix folder, whichever names 10x gave them."""
import gzip
import shutil
from pathlib import Path

# Name scanpy reads -> names seen in downloads
NAMES = {
    "barcodes.tsv": ("barcodes_fixed.tsv", "barcodes.tsv", "barcodes.tsv.gz"),
    "matrix.mtx": ("matrix.mtx", "matrix.mtx.gz"),
    "genes.tsv": ("features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"),
}


def stage_10x(source, target):
    """Copy the matrix folder to `target`, unzipped and under the names scanpy reads."""
    source, target = Path(source), Path(target)
    found = {}
    for name, candidates in NAMES.items():
        path = next((source / c for c in candidates if (source / c).exists()), None)
        if path is None:
            raise FileNotFoundError(f"No {' or '.join(candidates)} in {source}")
        found[name] = path

    target.mkdir(parents=True, exist_ok=True)
    for name, path in found.items():
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as src, open(target / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return target
