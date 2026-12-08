CELL_K = 18
DRUG_K = 9

CELL_PCA = 722
DRUG_PCA = 190

MAKEFLAGS += --always-make

all: data train calibrate test

# DATA
data: preprocess split transform

preprocess:
	python -m src.data.preprocess.tpm
	python -m src.data.preprocess.drug
	python -m src.data.preprocess.fingerprint
	python -m src.data.preprocess.chemberta
	python -m src.data.preprocess.gdsc
	python -m src.data.preprocess.qc_cell_lines

split:
	python -m src.data.split.cluster_cell_lines
	python -m src.data.split.cluster_drugs
	python -m src.data.split.split --cell-k $(CELL_K) --drug-k $(DRUG_K)
	python -m src.data.split.test_split

transform:
	python -m src.data.transform.tpm_pca $(CELL_PCA)
	python -m src.data.transform.fingerprint_pca $(DRUG_PCA)
	python -m src.data.transform.chemberta_pca $(DRUG_PCA)

# TRAIN
train:
	python -m src.train.tpm_chemberta
	python -m src.train.tpm_fingerprint
	python -m src.train.chemberta_only
	python -m src.train.fingerprint_only
	python -m src.train.tpm_only
	python -m src.train.chemberta_rand_perm_tpm

# CALIBRATE
calibrate:
	python -m src.calibrate.tpm_chemberta
	python -m src.calibrate.tpm_fingerprint
	python -m src.calibrate.chemberta_only
	python -m src.calibrate.fingerprint_only
	python -m src.calibrate.tpm_only
	python -m src.calibrate.chemberta_rand_perm_tpm

# TEST
test:
	python -m src.test.test
	python -m src.test.make_figures
