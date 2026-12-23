import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from annotate import name_clusters


def test_names_follow_the_genes_not_the_cluster_number():
    names = name_clusters({"0": ["CD79A", "MS4A1"], "1": ["LTB", "CD3D"]})
    assert names == {"0": "B cells", "1": "T cells"}


def test_top_ranked_marker_wins():
    assert name_clusters({"0": ["NKG7", "GNLY", "CD3D"]}) == {"0": "NK cells"}


def test_repeated_types_stay_distinct():
    names = name_clusters({"0": ["CD3D"], "4": ["IL7R"]})
    assert names == {"0": "T cells", "4": "T cells [4]"}


def test_cluster_without_known_markers_is_unknown():
    assert name_clusters({"0": ["GENE1"]}) == {"0": "Unknown"}
