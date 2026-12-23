import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tenx import stage_10x


def test_reads_gzipped_files_as_downloaded(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    for name in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
        (source / name).write_bytes(gzip.compress(name.encode()))

    out = stage_10x(source, tmp_path / "staged")

    assert (out / "barcodes.tsv").read_text() == "barcodes.tsv.gz"
    assert (out / "genes.tsv").read_text() == "features.tsv.gz"
    assert (out / "matrix.mtx").read_text() == "matrix.mtx.gz"


def test_prefers_the_repaired_barcode_file(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    for name in ("barcodes.tsv", "barcodes_fixed.tsv", "features.tsv", "matrix.mtx"):
        (source / name).write_text(name)

    out = stage_10x(source, tmp_path / "staged")

    assert (out / "barcodes.tsv").read_text() == "barcodes_fixed.tsv"


def test_names_the_missing_file_and_writes_nothing(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "barcodes.tsv").write_text("x")

    with pytest.raises(FileNotFoundError, match="matrix.mtx"):
        stage_10x(source, tmp_path / "staged")
    assert not (tmp_path / "staged").exists()
