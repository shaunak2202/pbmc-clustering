# Notes

## Recomputing the SC3 labels

The scripts `src/sc3_3k.R` and `src/sc3_10k.R` write `sc3_labels.csv` and `sc3_labels_10k.csv`. They read the `.h5ad` files the Python scripts save, so run those first. `run_pipeline.sh` handles the order if `Rscript` is installed.

```r
install.packages(c("BiocManager", "Matrix", "mclust", "cluster", "tibble"))
BiocManager::install(c("SC3", "SingleCellExperiment", "zellkonverter", "scater"))
```

## More about the numbers

- K-means is unstable on the small set (adjusted Rand index 0.74 ± 0.24 across seeds).
- Leiden (resolution 0.4) and SC3 (k=4) agree closely on the 3k set, with a normalised mutual information of 0.91. That is the best match over all the settings tried, not a typical one.
- `pbmc_10k.py` draws a comparison with the 3k set using numbers typed in from the April 2026 run.
