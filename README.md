# Can protein models tell how TetR fails?

Dylan Brown · BME 5360 · University of Vermont

Bacterial biosensors are built from proteins that sense a molecule and turn that sensing into a change in gene expression. TetR is one of the best studied. To engineer a regulator like this, you need to know which mutations break which part of the job. Two amino acid changes at the same position can fail in opposite ways. One leaves the reporter switched on even when it should be off. The other keeps it off even after the inducer arrives.

My question was: **can protein models tell those two outcomes apart when the position is held constant?**

The short version is that they can, but the evidence is much thinner than the headline numbers suggest. A classifier using only region and contact annotations reached **0.883 AUROC** on held-out positions, yet it necessarily tied every pair of substitutions at the same position. ESM2 ranked the two outcomes correctly in **83 of 96** matched pairs, but only **19 positions** supplied those pairs. Separating overall performance from evidence about individual substitutions is what this project is really about.

[How the project developed](#how-the-project-developed) · [Reproduce the analysis](#reproduce-the-analysis) · [Notebook guide](#notebook-guide) · [Checks and limitations](#checks-and-limitations)

## The biology

TetR is an allosteric transcription factor. It is a dimer with two jobs that sit in different places:

- **DNA binding.** The N-terminal domain binds the *tetO* operator and keeps the reporter off.
- **Ligand sensing.** The C-terminal domain binds the inducer, anhydrotetracycline (aTC). Binding changes the protein's shape, and that change travels through the structure to the DNA-binding domain, which lets go of the operator. The reporter turns on.

Allostery is the hard part. A mutation can damage the part of the protein that touches DNA, the part that binds the inducer, or the network of contacts that carries the signal between them. Each of those looks different in the assay, and each calls for a different fix if you are trying to build a better sensor.

## The assay and previous work

[Leander et al., PNAS (2020)](https://doi.org/10.1073/pnas.2002613117) measured the effect of substitutions using a reporter and aTC. I used the single-substitution calls from Dataset S1, worksheet `All_Mutations_Summary`. Two failure classes matter here.

| Assay label | What happened |
|---|---|
| B · broken repression | TetR failed to keep reporter expression low. This alone does not identify a DNA-binding defect. |
| D · dead response | Repression persisted and the reporter failed to respond to inducer. Several molecular defects could produce this outcome. |

I kept the labels at this level on purpose. The assay tells me what the cell did, not what happened to the protein, so I avoid claiming a molecular mechanism anywhere below.

Related work I am building on:

- [Leander et al., eLife (2022)](https://doi.org/10.7554/eLife.79932) combined screens of four related regulators with machine learning to study hotspot properties.
- [A 2025 study in JMB](https://doi.org/10.1016/j.jmb.2025.168998) combined TetR mutational data, machine learning and physical modeling.

My question is narrower than both. I look at **individual substitutions within a site**, and I compare pretrained scores, supervised models and learned representations under matched tests. This is a course project with an original analysis of published observations. I make no priority claim.

![Counts of B and D substitutions by sequence position](figures/fig1_mutation_labels.png)

**Figure 1.** Each bar counts substitutions at one position. Red counts extend downward to separate them visually from blue counts. The workbook supplied 1,018 B/D calls. Requiring a complete mapped backbone removed 34 D calls, leaving 290 B and 694 D substitutions across 155 positions. Blanks, dashes and wild type never serve as negatives. All results concern these two failure classes. The data cannot establish a universal fitness threshold or distinguish functional proteins from defective ones.

## How the project developed

The analysis grew in steps, and each step came from a problem with the one before it.

1. **Zero-shot comparison.** I started with the simplest test. I scored every substitution with ESM2 (sequence only) and ProteinMPNN (sequence plus backbone structure) and asked which score better separated B from D. ESM2 reached 0.826 AUROC and ProteinMPNN 0.752. This is what I presented in class. (Notebooks 01 to 03.)
2. **A confound.** The B calls cluster in the DNA-binding region and the D calls cluster in the ligand-binding region. A model could do well just by recognizing where a position sits. A classifier using only region and contact annotations reached 0.883, higher than either pretrained model. (Notebook 04.)
3. **A fairer test.** I compared B and D substitutions at the *same* position, where location cannot help. Both pretrained scores still ranked B above D more often than expected by chance. ESM2 was ahead on the point estimate, but 19 sites cannot establish that it beats ProteinMPNN. (Notebooks 04 and 10.)
4. **Supervised models.** I trained classifiers on the scores and substitution chemistry. Overall AUROC rose to 0.945 and above, but mean same-site concordance (0.768 to 0.816) stayed below ESM2 alone (0.846). (Notebooks 04 and 05.)
5. **Looking inside ESM2.** I compared wild-type and mutant hidden vectors at every position, splitting the change into a local part and a distant part. The gains were small and uncertain. A layer scan did not change that. (Notebooks 06 and 07.)
6. **Sparse autoencoders.** I asked whether a sparse representation of the activation change keeps useful information. Reconstruction improved with more active units, but prediction barely did. (Notebooks 07 and 08.)
7. **Is the screen big enough?** Learning curves showed overall performance flattening, while the same-site comparison stays limited by how few positions contain both classes. (Notebook 09.)
8. **Auditing the headline metric.** Finally I asked why overall AUROC and same-site concordance tell such different stories. Only 0.048% of B–D comparisons are same-site, so the overall number mostly measures between-site ranking. (Notebook 10.)

## What can location explain?

The DNA-binding region contains 219 B calls among 248 substitutions. The ligand-binding region contains only 34 among 585. A model can therefore score well simply by recognizing the region. I kept all substitutions from a position together when splitting training and test data. A separate test compares B and D substitutions at identical positions.

![Grouped classification and matched-pair controls](figures/fig6_controls.png)

**Figure 6.** Left, Notebook 04 compares raw scores and supervised controls over 20 grouped partitions. The green oracle uses other labels at the same site and is diagnostic only. Right, each B–D pair contributes equally. ESM2 ranks B higher in 86.5% of pairs and ProteinMPNN in 85.4%. Pairs from the same position share information.

| Input to classifier or score | Overall AUROC | Average precision | Mean same-site concordance |
|---|---:|---:|---:|
| ESM2 alone, zero-shot | 0.826 | 0.701 | 0.846 |
| ProteinMPNN alone, zero-shot | 0.752 | 0.536 | 0.750 |
| Region + contact | 0.883 | 0.787 | 0.500 |
| Baseline including both scores and substitution chemistry | 0.945 | 0.898 | 0.768 |
| Baseline + local ESM2 changes | 0.949 | 0.905 | 0.816 |
| Baseline + local and distant changes | 0.951 | 0.911 | 0.789 |

The last column weights **each mixed position equally**. That is why ProteinMPNN shows 0.854 in the pooled pair result and 0.750 here: a position with many possible pairs counts more in the pooled calculation. Ties earn half credit. AUROC asks how often a B example outranks a D example across the screen. Average precision summarizes how well B examples concentrate near the top of the ranking. B prevalence is 29.5%.

Supervised rows use the same [five fixed folds](data/folds.csv) from Notebooks 06 to 09. The repeated, class-balanced fits in Figure 6 use a different evaluation protocol. Zero-shot scores use no assay labels for training. The supervised classifiers do, so their gains include the benefit of supervision.

## Why an overall AUROC of 0.951 can be misleading

Only **96 of 201,260 possible B–D comparisons (0.048%)** involve substitutions at the same position. Different-position pairs can also reflect substitution effects. To see how sensitive AUROC is to the assignment of scores within positions, I kept each position's scores and randomly reassigned them to substitutions at that position. Notebook 10 computes the exact expected result of that shuffle.

![Observed and shuffled AUROC alongside paired same-position differences](figures/fig14_ranking_audit.png)

**Figure 14.** The local + distant classifier goes from 0.9505 to an expected 0.9436 after shuffling. Same-site ranking falls to chance in expectation. The overall metric barely moves because most positions contain only one observed class. This test preserves position-level score distributions. It does not measure a causal contribution of location.

Do the pretrained models still detect differences at a fixed position? Under a null that exchanges B/D labels among substitutions at each mixed position while preserving class counts, both frozen scores rank B above D more often than expected. The [exact one-sided tests](results/exact_site_tests.csv) give adjusted p = 0.000026 for ESM2 and 0.00378 for ProteinMPNN, correcting for the two frozen scores only. These exploratory tests use the same 19 sites as earlier analyses. They do not establish that one model beats the other.

The closest supervised result to ESM2 was the dense autoencoder at 0.851 versus 0.846. Its [paired difference](results/same_site_vs_esm2.csv) was +0.0044 with a 95% position-bootstrap interval from −0.175 to +0.162. None of the supervised models in this figure showed a clear same-position advantage over ESM2. Intervals condition on the fitted predictions. The dense and sparse models here use the three-seed results from Notebook 07.

## What did the neural network representations add?

I kept [ESM2-35M](https://huggingface.co/facebook/esm2_t12_35M_UR50D) frozen. For every substitution I compared wild-type and mutant hidden vectors at each sequence position. Local summaries use cosine distance at the changed residue and the mean across neighbors one to five positions away. Distant summaries use the mean and 90th percentile at least 12 positions away in sequence. Sequence separation does not imply physical distance, so I am not claiming these capture the allosteric path through the structure.

Adding local summaries raised AUROC by 0.0032 (paired 95% interval −0.0012 to 0.0079). Adding distant summaries raised it by a further 0.0020 (−0.0008 to 0.0050). Both gains are small and uncertain. The layer scan below explores where the signal appeared. Layer 12 was fixed for the autoencoders.

![Three classification metrics across the twelve ESM2 layers](figures/fig9_layers.png)

**Figure 9.** Overall AUROC varied by less than 0.008 across 24 configurations. Layer 12 with distant context had the highest observed AUROC. Layer 1 with distant context had the highest same-site estimate. Comparing many configurations on these folds makes these maxima exploratory.

## Does sparsity preserve useful information?

I wanted to know whether a sparse, more interpretable view of ESM2's internal change still carries the signal. I trained a 512-unit autoencoder to reconstruct the 480-dimensional change in the final ESM2 vector at the substituted residue. It learned from training-fold vectors without phenotype labels. A second classifier used the learned features alongside the local model inputs. A dense control used the same architecture and data without the top-k constraint. This tests a representation of **changes in activations** on one protein.

![Reconstruction and prediction across eight sparsity conditions](figures/fig11_sparsity.png)

**Figure 11.** Eight configurations × five folds × five seeds gave 200 fits. Pale lines show individual seeds, dark lines show ensemble scores or mean reconstruction. The dashed line is the local classifier. From four active units to the dense model, held-out reconstruction R² rose from 0.747 to 0.862. AUROC changed from 0.941 to 0.946. **Every autoencoder configuration fell below the local classifier on overall AUROC and average precision.** Better reconstruction brought little extra predictive value here.

![Site-by-site difference in same-position concordance](figures/fig12_site_sensitivity.png)

**Figure 12.** SAE-16 scored below dense at three positions, above it at one and tied at 15. Its mean difference was −6.58 percentage points (95% interval −15.79 to +0.44). The difference remained negative after omitting any single position from the summary. The interval still includes zero. Three-seed results in Notebook 07 and five-seed results in Notebook 08 share the first three seeds.

## Is the screen large enough?

![Learning curves with repeated position subsampling](figures/fig13_learning_curves.png)

**Figure 13.** Each smaller fraction uses 30 matched subsets of the available training positions. Test folds stay fixed. Shading covers the middle 80% of subset results. At full coverage there is one reference fit per fold. The local model's median AUROC rose from 0.908 at 10% coverage to 0.946 at 75% and 0.949 at full coverage. Same-site concordance changed from 0.820 at 75% to 0.816 at full coverage. The overall curve flattens within this screen. Only 98 of 984 substitutions contribute to the same-site comparison, limiting precision even with the full training set.

## What I take from this

- Overall AUROC rewards knowing *where* a mutation is. It says very little about whether a model can tell *how* a mutation fails.
- Pretrained models carry real same-site signal. ESM2 and ProteinMPNN both beat chance at fixed positions, and nothing I trained clearly beat ESM2 there.
- The limiting factor is the data, not the model. Only 19 positions have both classes, and more training runs do not create more independent positions. A screen designed with several substitutions per site would answer this question much better.

## Additional inference figures

<details>
<summary>Zero-shot comparison, disagreement and attention · Figures 2–5</summary>

![Zero-shot comparison with and without flagged positions](figures/fig2_model_comparison.png)

**Figure 2.** The raw ESM2 minus ProteinMPNN AUROC difference was +0.074 (paired position bootstrap −0.013 to +0.164). Removing 5 Å contacts left the observed ordering unchanged. The new [drug-only check](results/drug_only_sensitivity.csv) gives the same ordering.

![Damage score distributions by phenotype](figures/fig3_damage_by_class.png)

**Figure 3.** Each score is log probability of the original amino acid minus log probability of the substitute. The orange lines mark medians and boxes span the middle half. Model scales differ. Within each model B tends to score higher.

![Percentile ranks after contact exclusion](figures/fig4_model_disagreement.png)

**Figure 4.** The 847 substitutions outside flagged positions are ranked separately by each model. Above the diagonal ESM2 ranks a substitution as more damaging. In the separate [regional analysis](results/metrics_by_region.csv), ProteinMPNN had higher AUROC in the ligand-binding region (0.856 vs 0.682). Subgroup estimates are descriptive.

![Wild-type attention received by position](figures/fig5_attention.png)

**Figure 5.** Wild-type attention is averaged across heads and layers and summarized over sequence separations of at least ten. Both labels at a mixed position share the same value. This is not a mutation-specific causal explanation.

</details>

<details>
<summary>Ranking, embedding profiles and feature masking · Figures 7, 8 and 10</summary>

![Leave-one-mixed-position-out rankers](figures/fig7_within_position_ranker.png)

**Figure 7.** A pointwise classifier trained on scores and chemistry reached 0.886 mean concordance under leave-one-mixed-position-out testing. Its 0.039 gain over raw ESM2 had an interval of −0.053 to +0.132. The pairwise training objective showed no clear advantage. This split differs from the five-fold evaluation.

![Embedding summaries and a selected pair](figures/fig8_esm2_embedding_context.png)

**Figure 8.** The right panel shows the held-out pair with the largest increase in B–D score separation after adding distant features. It was selected after examining the predictions and is a best-case illustration.

![Paired contrasts for the three-seed SAE](figures/fig10_sae_contrasts.png)

**Figure 10.** Differences are SAE minus each comparator. Masking five units selected by training-fold contribution variability increased AUROC by 0.0037. The interval barely excluded zero, with multiple comparisons and only one changed same-site score. This exploratory result concerns the fitted classifier. It does not identify molecular pathways.

</details>

## Reproduce the analysis

Use Python 3.12. Start in the directory containing this README. Saved arrays allow inspection without a GPU or model downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
jupyter lab
```

Open each notebook with the environment above. Run cells in order with a fresh kernel. Use a working copy because running cells replaces generated results. The default route reads the saved pretrained probabilities and embeddings. Notebooks 07 and 08 still train their own autoencoders. For fresh pretrained inference see [reproduction notes](REPRODUCE.md).

## Notebook guide

| Notebook | Experiment | Outputs |
|---|---|---|
| [01](notebooks/01_labels_and_structure.ipynb) | Workbook and structure mapping | Fig. 1, labels |
| [02](notebooks/02_model_scores.ipynb) | Pretrained probabilities and attention | [Variant scores](results/variant_scores.csv) |
| [03](notebooks/03_analysis.ipynb) | Overall and regional comparison | Figs. 2–5 |
| [04](notebooks/04_controls_and_baselines.ipynb) | Controls and within-site permutations | Fig. 6 |
| [05](notebooks/05_within_position_ranker.ipynb) | Pointwise and pairwise training | Fig. 7 |
| [06](notebooks/06_esm2_embedding_context.ipynb) | Local and distant features | Fig. 8 |
| [07](notebooks/07_layers_and_sae.ipynb) | Layer scan, three-seed SAE and ablation | Figs. 9–10 |
| [08](notebooks/08_sparsity_sweep.ipynb) | Five-seed sparsity sweep | Figs. 11–12 |
| [09](notebooks/09_position_learning_curves.ipynb) | Learning curves | Fig. 13 |
| [10](notebooks/10_ranking_audit.ipynb) | Within-position shuffle and exact conditional tests | Fig. 14 |

## Checks and limitations

- [4AC0](https://www.rcsb.org/structure/4AC0) supplies chain A only. [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) conditions on the backbone and other residues. The model received one conformation. The interface annotation is a helix-based proxy.
- The historical contact flag includes all nonwater heteroatoms, including phosphate and magnesium. A separate minocycline-only exclusion retained 856 variants and gave AUROCs of 0.8205 and 0.7536. The structure ligand differs from the assay inducer.
- The 34 excluded substitutions all belonged to D. All paired model conclusions apply to the mapped subset. The screen has no independent protein-level test set.
- Paired intervals resample positions. For supervised models they condition on fixed out-of-fold predictions. They omit uncertainty from refitting and repeated model exploration. More training runs do not increase the number of independent experimental positions.
- The [verification script](verify.py) checks source calls, alignment, folds and metrics. [Reproduction notes](REPRODUCE.md) document cached inputs and known limits.
