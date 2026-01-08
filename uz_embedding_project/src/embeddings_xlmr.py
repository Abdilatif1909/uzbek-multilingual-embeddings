from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

class XLMREmbedder:
    def __init__(self, model_name="xlm-roberta-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        # CLS token (0-index)
        embedding = outputs.last_hidden_state[:, 0, :]
        return embedding.squeeze().numpy()

    @staticmethod
    def cosine_similarity(vec1, vec2) -> float:
        return np.dot(vec1, vec2) / (
            np.linalg.norm(vec1) * np.linalg.norm(vec2)
        )
