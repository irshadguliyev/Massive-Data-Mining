CELL_K = 18
DRUG_K = 9
PCA_THRESHOLD = 0.99

MAKEFLAGS += --always-make

all: data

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
	python -m src.data.transform.tpm_pca $(PCA_THRESHOLD)
	python -m src.data.transform.fingerprint_pca $(PCA_THRESHOLD)
	python -m src.data.transform.chemberta_pca $(PCA_THRESHOLD)

