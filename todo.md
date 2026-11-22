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
  - [x] Globally:
    - [x] Test accuracy
    - [x] Calibration coverage & interval length
  - [x] Per-drug
    - [x] Drug RMSE vs individual error scatter plot
    - [x] Drug RMSE vs coverage / calibration interval length scatter plot
  - [x] Per-cell-line
    - [x] Cell-line RMSE vs individual error scatter plot
    - [x] Cell-line RMSE vs coverage / calibration interval length scatter plot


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
