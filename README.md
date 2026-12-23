# PBMC clustering comparison

Seven clustering methods run on the same single-cell RNA data, to see which ones recover the known blood cell types. The data is two public 10x Genomics sets of human blood cells (PBMCs), one with about 2,700 cells and one with about 11,000.

| Method | 3k: types found (of 6) | 10k: types found (of 10) | 10k silhouette | 10k Davies-Bouldin |
|---|---|---|---|---|
| K-means | 4 | 8 | 0.52 | 0.71 |
| Hierarchical (Ward) | 6 | 8 | 0.51 | 0.68 |
| DBSCAN | 5 | 7 | 0.37 | 0.51 |
| HDBSCAN | 4 | 8 | 0.55 | 0.59 |
| Leiden | 6 | 8 | 0.37 | 1.18 |
| scVI + Leiden | 6 | 10 | 0.20 | 1.50 |
| SC3 | 5 | 7 | 0.40 | 1.46 |

scVI + Leiden has the worst silhouette score on the 10k set and is the only method that finds all ten cell types. HDBSCAN has the best silhouette and misses two. Picking a method by silhouette alone would have picked the wrong one here.

The saved numbers are in [`results/`](results/).

## Getting the data

It isn't in the repo because of its size. Download both from [10x Genomics](https://www.10xgenomics.com/resources/datasets) and unpack them in the project root:

- PBMC 3k, "Gene / cell matrix (filtered)": move its `hg19/` folder to the project root
- PBMC 10k v3, "Feature / cell matrix (filtered)", as `filtered_feature_bc_matrix/`

The `.gz` files can stay compressed.

## Running it

Use Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r src/requirements.txt
bash run_pipeline.sh
```

This runs everything, and scVI training makes it slow without a GPU. Preprocessed data is saved as `.h5ad` files in the project root and reused on later runs. Plots go to `src/figures/` and tables to `src/results/`.

SC3 is an R package. Its labels are committed (`sc3_labels.csv`, `sc3_labels_10k.csv`), so you can skip R. To recompute them:

```r
install.packages(c("BiocManager", "Matrix", "mclust", "cluster", "tibble"))
BiocManager::install(c("SC3", "SingleCellExperiment", "zellkonverter", "scater"))
```

## How methods are compared

All methods except scVI start from the same filtering, normalisation and PCA. scVI learns its own representation from the counts. Each method's settings are swept, and the chosen configuration is scored four ways: cluster separation, agreement across ten random seeds, agreement across ten 80% subsamples, and marker genes for each known cell type.

`pbmc_3k_magic.py` repeats the 3k run after MAGIC imputation, to see whether smoothing the data changes the answer.

## Reading the numbers

- DBSCAN runs on the UMAP embedding and the others on PCA or the scVI space, so silhouette values are not strictly comparable between rows.
- A type counts as found when a cluster shows its marker genes. That is a lower bar than labelling every cell correctly.
- The 3k summary table is typed into `pbmc_3k.py` from an earlier run, so re-running the script does not update every value in it.
- K-means is unstable on the small set (adjusted Rand index 0.74 ± 0.24 across seeds).
- Leiden (resolution 0.4) and SC3 (k=4) agree closely on the 3k set, with a normalised mutual information of 0.91. That is the best match over all the settings tried, not a typical one.
