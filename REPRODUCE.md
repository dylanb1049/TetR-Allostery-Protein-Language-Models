# Reproduction notes

## Files and environment

The saved analysis is self-contained for inspection. Install [requirements.txt](requirements.txt) for notebook execution. It lists dependencies rather than an exact VACC lockfile. The original package versions and ProteinMPNN Git revision were not all recorded. For an environment record on a new run, save the output of `python -m pip freeze` and `git -C ProteinMPNN rev-parse HEAD` if the repository was cloned.

Notebook 01 reads the supplied [Dataset S1](https://doi.org/10.1073/pnas.2002613117) spreadsheet with openpyxl and uses the [4AC0 coordinates](https://www.rcsb.org/structure/4AC0). The workbook starts at position 2. A leading methionine completes the 207-residue sequence. Regions approximate helices 1–3, 4, 5–7 and 8–9. Loops are assigned to their nearest helix. All measured variants were mapped before filtering. See [raw input notes](data/raw/README).

## Cached and fresh runs

1. Start with `python verify.py` from the repository root. It reads the original single-sheet spreadsheet XML independently of pandas, checks mutation identity, contacts, folds and saved predictions, and recalculates the principal classification metrics for the embedding and autoencoder comparisons.
2. Run 01–10 in order. Launch notebooks from the project root or its notebooks directory. The figure files and summary tables are included, so notebook output cells have been cleared. Keep an untouched copy of results for comparisons.
3. In 02, the default reads ESM2 log probabilities, the attention matrix and ProteinMPNN conditional probabilities. Set RECOMPUTE to True to download [ESM2](https://huggingface.co/facebook/esm2_t12_35M_UR50D) and clone [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) with Git. This requires internet access and runs third-party code. The supplied ProteinMPNN archive contains four conditional passes, averaged in log space. The ESM2 model is masked one position at a time. Neither pretrained network was fine-tuned.
4. In 06, set RECOMPUTE to True for new ESM2 profiles. Keep full mode. For a fresh run of 07, move the cached layer_scan_*.npz out of results first. Run 07 before 08. The 08 sweep saves completed folds under results/sweep_cache_*. Move these folders out before rerunning modified training code. CPU is supported. GPU results can differ slightly. The saved arrays contain scores, not trained autoencoder weights.
5. Rerun verification after the entire series. Each notebook overwrites its own outputs. Do not combine incomplete runs with an earlier analysis.

## Analysis decisions

- The original five-fold assignment from stratified grouped splitting (seed 42) is fixed in data/folds.csv to avoid version-dependent changes. Notebooks 06–09 fit scaling and logistic regression on training rows. The original baseline includes region, contact, the two pretrained scores, absolute hydropathy and volume changes, and negative BLOSUM62. Notebook 04 uses different, repeated grouped splits and a balanced loss. Notebook 05 holds out each mixed position separately.
- The sparse and dense networks use training-fold centering and scaling, Adam at 0.002, 35 epochs and batches of 64. Each run adds a scaled feature block to the local classifier. Ensemble metrics use averaged held-out probabilities. Seed traces reflect training variability. The local model is a reference with no autoencoder.
- The learning-curve analysis refits logistic classifiers only. In each of five folds it uses nested random subsets at 10%, 25%, 50% and 75% of available positions, then a single 100% fit. Three models give 1,815 classifier fits. Subset ranges are descriptive. This experiment does not measure autoencoder sample requirements.
- Filters and sensitivity analyses concern this assay. Region membership and contact flags do not use assay labels. The position oracle uses labels and is excluded from predictive models. Attention, feature masking and case plots support descriptive interpretation only.

## Submission checks

Notebook 05, its tables and Figure 7 were restored from the earlier results bundle. Its variant_scores.csv matched the VACC input byte for byte. The workbook, structure, model probabilities, activation caches, tables and all 14 figures are included. The external model checkout, environment-specific paths, temporary files, obsolete notebook generator, redundant sweep caches and unnumbered scratch notebook are excluded.

Preparation checks included replaying notebooks 02–06 and 09 from saved inputs and checking the layer scan and sweep setup. A local environment lacked openpyxl, so the workbook calls were independently checked from XML. Local numerical libraries issued matrix-operation warnings during replay. The saved and replayed classification results agreed within numerical tolerance. The full pretrained inference and 230 autoencoder fits were performed on VACC and were not repeated in the packaging check.

## Final score audit

Notebook 10 uses the saved held-out predictions from 06 and 07 and raw scores from 02. It can run by itself without a GPU. For each frozen model, integer pair credits let the notebook combine exact within-site label permutations without enumerating their full Cartesian product. No trained-model predictions enter those exact tests. The score shuffle is a separate descriptive check. Its expected AUROC was also verified with the rank-sum identity.
