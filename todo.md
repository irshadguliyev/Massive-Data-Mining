# Data
## Preprocess
- [x] (IC50, drug name, cell line)
- [x] (cell line, TPM)
- [x] (drug name, ChemBERTa)
- [x] (drug name, fingerprint)
- [ ] (IC50, rand perm TPM, drug name)

## Split
- [x] K-means sweep & cluster drugs
- [x] K-means sweep & cluster cell lines
- [x] Create test/train split
- [x] Create 5 folds

## Transform
- [ ] PCA sweep & save components for TPM
- [ ] PCA sweep & save components for ChemBERTa
- [ ] PCA sweep & save components for Fingerprints


# Models
- [x] f(drug, cell line)
- [x] f(drug)
- [x] f(cell line)


# Training
## Train Sub-models
Variants:
- [ ] f(ChemBERTa, TPM)
- [ ] f(fingerprint, TPM)
- [ ] f(ChemBERTa)
- [ ] f(TPM)
- [ ] f(ChemBERTa, rand perm TPM)

## Calibrate
For each variant:
- [ ] Create ensemble models
- [ ] Calibrate each ensemble with CV+


# Testing
For each variant:
  - [ ] Test accuracy
  - [ ] Test calibration
  - [ ] Plot performance & calibration:
    - [ ] Globally
    - [ ] Per-drug
    - [ ] Per-cell-line


# Write-up
- [ ] Abstract
- [ ] Introduction
- [ ] Related Works
- [ ] Methodology
  - [ ] Data
    - [ ] Datasets
    - [ ] Clustering
    - [ ] Splits
  - [ ] Models
  - [ ] Training & validation loss/calibration
  - [ ] Results
    - [ ] Test accuracy
    - [ ] Test calibration
    - [ ] Global
    - [ ] Per-drug
    - [ ] Per-cell-line
- [ ] Ablation
  - [ ] Fingerprint
  - [ ] Only drugs
  - [ ] Only cell-lines
  - [ ] Randomly permuted TPM
- [ ] Conclusion
- [ ] References
