# Data

https://cellmodelpassports.sanger.ac.uk/downloads
- GDSC2 IC50 Data
- Compound Annotation
- RNA-Seq Summary

# Processing

- RNA-Seq Summary: cell line -> transcriptomics
- pubchempy: Compound Annotation -> SMILES
- rdkit: SMILES -> molecular graph object -> drug embedding
- ChemBERTa-2: SMILES -> drug embedding

# Methodology

## Uncertainty

Isolate a calibration set from the training data, to obtain a calibrated prediction interval.

## Distribution Shift

Observe how accurate both the predicted IC50 value and confidence interval remain under various distribution shifts.

- Unseen cell lines
- Unseen drug clusters
- Unseen cell lines & drug clusters

## Variants

Compare different drug embeddings:

- ECFP fingerprints
- ChemBERTa-2

## Ablation

Compare how our full model performs (both globally and in each drug/cell-line subsets) compared to one trained on:

- Only drugs
- Only cell-lines
- Randomly permuted transcriptomic data
  
# Reference Papers

- Adam et al., “Machine learning approaches to drug response prediction: challenges and recent progress,” npj Precision Oncology, 2020. This is a useful general overview of the drug-response prediction problem.
- Sharifi-Noghabi et al., “Drug sensitivity prediction from cell line-based pharmacogenomics data: guidelines for developing machine learning models,” Briefings in Bioinformatics, 2021.
- Ahmad et al., “ChemBERTa-2: Towards Chemical Foundation Models,” 2022.
- Xia et al., “TransCDR: a deep learning model for enhancing the generalizability of drug activity prediction through transfer learning and multimodal data fusion,” BMC Biology, 2024.
- Lenhof et al., “Reliable anti-cancer drug sensitivity prediction and prioritization,” Scientific Reports, 2024.
- Codicè et al., “The specification game: rethinking the evaluation of drug response prediction for precision oncology,” Journal of Cheminformatics, 2025.
