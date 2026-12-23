"""Name clusters from their marker genes.

Leiden numbers clusters by size, and both the numbers and the count can change
with library versions, so a fixed "cluster 3 is B cells" table goes wrong.
"""

PBMC_MARKERS = {
    "T cells": ["CD3D", "CD3E", "IL7R"],
    "NK cells": ["GNLY", "NKG7", "GZMB", "PRF1"],
    "B cells": ["MS4A1", "CD79A", "CD79B"],
    "Monocytes (CD14+)": ["CD14", "LYZ", "S100A8", "S100A9"],
    "Monocytes (CD16+)": ["FCGR3A", "MS4A7"],
    "Dendritic cells": ["FCER1A", "CLEC10A"],
    "Platelets": ["PPBP", "PF4"],
}


def name_clusters(top_genes, markers=PBMC_MARKERS):
    """Map cluster -> cell type, given each cluster's genes ordered best first.

    Markers near the top of the list count for more. Names stay unique: a second
    cluster of the same type gets its number added.
    """
    names = {}
    for cluster, genes in top_genes.items():
        rank = {gene: i for i, gene in enumerate(genes)}
        scores = {cell_type: sum(1 / (rank[g] + 1) for g in known if g in rank)
                  for cell_type, known in markers.items()}
        best = max(scores, key=scores.get)
        name = best if scores[best] > 0 else "Unknown"
        names[cluster] = f"{name} [{cluster}]" if name in names.values() else name
    return names
