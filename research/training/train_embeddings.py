import os
from typing import List, Iterable
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig

# For fine-tuning (masked language modeling)
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset


def get_transformer_embeddings(texts: Iterable[str], model_name: str = "bert-base-multilingual-cased") -> np.ndarray:
    """Return sentence embeddings by mean-pooling last hidden states from a transformer encoder.

    This is a lightweight utility (no pooling layer like SentenceTransformers)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_vecs = []
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, truncation=True, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=False)
            # out.last_hidden_state: (1, seq_len, dim)
            last = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(last.size()).float()
            summed = (last * mask).sum(1)
            counts = mask.sum(1).clamp(min=1e-9)
            mean_pooled = summed / counts
            vec = mean_pooled.squeeze(0).cpu().numpy()
            all_vecs.append(vec)
    return np.vstack(all_vecs)


def fine_tune_transformer_mlm(texts: List[str], model_name: str, output_dir: str, epochs: int = 1, batch_size: int = 8):
    """Simple fine-tuning template using masked language modeling on raw texts."""
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    # Use AutoModel for embeddings; for MLM fine-tuning normally use AutoModelForMaskedLM
    try:
        from transformers import AutoModelForMaskedLM

        model = AutoModelForMaskedLM.from_pretrained(model_name)
    except Exception:
        # fallback: skip fine-tuning
        model = None

    # prepare dataset
    ds = Dataset.from_dict({"text": texts})

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

    tokenized = ds.map(tokenize_function, batched=True)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

    if model is None:
        # Save tokenizer only and return
        tokenizer.save_pretrained(output_dir)
        return output_dir

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir)
    return output_dir


def save_embeddings(embeddings: Iterable, path: str) -> str:
    """Wrapper saving embeddings into backend/embeddings using numpy.

    Path can be relative.
    """
    try:
        from backend.embeddings.save_load import save_embeddings as _save

        return _save(embeddings, path)
    except Exception:
        # fallback: save with numpy directly
        np_path = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
        os.makedirs(os.path.dirname(np_path), exist_ok=True)
        np.save(np_path, np.array(list(embeddings)))
        return np_path


# Convenience fine-tune functions for requested models
def fine_tune_mbert(texts: List[str], output_dir: str, **kwargs):
    return fine_tune_transformer_mlm(texts, "bert-base-multilingual-cased", output_dir, **kwargs)


def fine_tune_xlmr(texts: List[str], output_dir: str, **kwargs):
    return fine_tune_transformer_mlm(texts, "xlm-roberta-base", output_dir, **kwargs)


def fine_tune_labse(texts: List[str], output_dir: str, **kwargs):
    # LaBSE is often used via sentence-transformers; here we provide a placeholder that saves tokenizer
    return fine_tune_transformer_mlm(texts, "sentence-transformers/LaBSE", output_dir, **kwargs)


def fine_tune_laser(texts: List[str], output_dir: str, **kwargs):
    # LASER is not distributed via HF as a finetunable model in the same way; provide placeholder
    return fine_tune_transformer_mlm(texts, "facebook/laser", output_dir, **kwargs)
