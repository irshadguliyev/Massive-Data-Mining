# Data
## Preprocess
- [x] (IC50, drug name, cell line)
- [x] (cell line, TPM)
- [x] (drug name, ChemBERTa)
- [x] (drug name, fingerprint)
- [x] (IC50, rand perm TPM, drug name)

## Split
- [x] K-means sweep & cluster drugs
- [x] K-means sweep & cluster cell lines
- [x] Create test/train split
- [x] Create 5 folds

## Transform
- [x] PCA sweep & save components for TPM
- [x] PCA sweep & save components for ChemBERTa
- [x] PCA sweep & save components for Fingerprints


# Models
- [x] f(drug, cell line)
- [x] f(drug)
- [x] f(cell line)


# Training
## Train Sub-models
Variants:
- [x] f(ChemBERTa, TPM)
- [x] f(fingerprint, TPM)
- [x] f(ChemBERTa)
- [x] f(fingerprint)
- [x] f(TPM)
- [x] f(ChemBERTa, rand perm TPM)

## Calibrate
For each variant:
- [x] Create ensemble models
- [x] Calibrate each ensemble with CV+


# Testing
For each variant:
  - [x] Test accuracy
  - [x] Test calibration
  - [x] Plot performance & calibration:
    - [x] Globally
    - [x] Per-drug
    - [x] Per-cell-line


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
