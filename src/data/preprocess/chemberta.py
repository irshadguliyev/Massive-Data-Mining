import os
import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModel

class Chemberta(Dataset):
    RAW_PATH = 'data/processed/drug.json'
    SAVE_TENSOR = 'data/processed/chemberta.pt'

    @classmethod
    def load(cls):
        with open(cls.RAW_PATH, 'r') as f:
            smiles_list = json.load(f)

        tokenizer = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        model = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        model.eval()

        embeddings = []
        with torch.no_grad():
            for smiles in smiles_list:
                inputs = tokenizer(smiles, return_tensors="pt")
                outputs = model(**inputs)
                token_embeddings = outputs.last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1)
                embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1)
                embeddings.append(embedding.squeeze())

        tensor = torch.stack(embeddings)
        if not os.path.exists(os.path.dirname(cls.SAVE_TENSOR)):
            os.makedirs(os.path.dirname(cls.SAVE_TENSOR))
        torch.save(tensor, cls.SAVE_TENSOR)

        print(tensor.shape)
    
    def __init__(self):
        self.tensor = torch.load(self.SAVE_TENSOR)

    def __len__(self):
        return self.tensor.size(0)
    
    def __getitem__(self, idx):
        return self.tensor[idx]

if __name__ == '__main__':
    Chemberta.load()
