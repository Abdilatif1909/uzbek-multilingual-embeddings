# Uzbek Multilingual Word Embeddings  
**FastText and XLM-R Experimental Framework**

## 📌 Overview (English)

This repository contains the complete experimental framework used in the research paper:

**“Evaluation of Multilingual Word Embedding Models for the Uzbek Language: An Experimental Study Using FastText and XLM-R.”**

The project provides an open and reproducible implementation for evaluating static and contextual word embedding models on Uzbek language data. The main focus is on comparing FastText-based Word2Vec embeddings with transformer-based XLM-R embeddings using semantic similarity tasks.

The repository is intended for researchers, graduate students, and practitioners working on Natural Language Processing (NLP) for low-resource languages, particularly Uzbek.

---

## 🧠 Research Objectives

- To evaluate the effectiveness of multilingual word embedding models for the Uzbek language  
- To compare static embeddings (FastText / Word2Vec) with contextual embeddings (XLM-R)  
- To analyze semantic similarity at both word and sentence levels  
- To provide a reproducible experimental framework for Uzbek NLP research  

---

## 🏗️ Project Structure

├── uz_embedding_project/
│ ├── src/
│ │ ├── train_embeddings.py
│ │ ├── evaluate.py
│ │ ├── preprocessing.py
│ │ ├── embeddings_xlmr.py
│ │ └── utils.py
│ ├── data/
│ │ └── corpus.txt
│ └── models/
│ ├── fasttext_uz.model
│ └── xlmr_embeddings.json
├── backend/
├── docs/
├── research/
└── README.md

---

## ⚙️ Methods

### 🔹 Static Embeddings
- FastText-based Word2Vec model
- Trained on a domain-specific Uzbek corpus
- Word-level semantic similarity evaluation

### 🔹 Contextual Embeddings
- XLM-R (Cross-lingual RoBERTa)
- Pre-trained multilingual transformer
- Sentence-level semantic similarity evaluation using CLS token embeddings

### 🔹 Evaluation Metric
- Cosine similarity is used as a unified evaluation metric for all models

---

## ▶️ How to Run the Experiments

### 1. Activate virtual environment
```bash
.\.venv\Scripts\activate

2. Train embeddings
cd uz_embedding_project/src
python train_embeddings.py
3. Evaluate similarity
python evaluate.py
Experimental Results (Summary)

XLM-R demonstrates strong semantic representation capability, achieving very high cosine similarity scores for semantically related Uzbek sentences.

Word2Vec (FastText) shows sensitivity to corpus size and word co-occurrence statistics, resulting in lower or unstable similarity scores under limited data conditions.

These results confirm the effectiveness of transformer-based multilingual models for low-resource languages.
Reproducibility

All experiments reported in the associated research paper can be fully reproduced using the code and configuration files provided in this repository. The project is designed with modular components to support future extensions and additional embedding models.
Related Publication

If you use this repository in your research, please cite the following paper:

Evaluation of Multilingual Word Embedding Models for the Uzbek Language: An Experimental Study Using FastText and XLM-R.
Author

Abdilatif Meyliyev
PhD Researcher in Natural Language Processing
Uzbekistan

Loyiha haqida (O‘zbekcha)

Ushbu GitHub repository o‘zbek tili uchun ko‘p tilli word embedding modellarini baholashga bag‘ishlangan ilmiy tadqiqot doirasida yaratilgan.

Loyihada:

FastText (Word2Vec) asosidagi statik embeddinglar

XLM-R asosidagi kontekstual embeddinglar

o‘zaro taqqoslanadi va semantik o‘xshashlik vazifasi orqali baholanadi.
Loyiha maqsadi

O‘zbek tili uchun embedding modellarini baholash

Statik va kontekstual modellarni solishtirish

Past-resurs tillar uchun samarali NLP yechimlarni aniqlash

Takrorlanadigan (reproducible) ilmiy eksperiment yaratish
Eksperimentlar

Word2Vec modeli kichik, mavzuga yo‘naltirilgan korpusda o‘qitiladi

XLM-R modeli oldindan o‘qitilgan holatda ishlatiladi

Baholash cosine similarity metrikasi asosida amalga oshiriladi
Ochiqlik va takrorlanish

Loyihada keltirilgan barcha tajribalar ochiq manbada taqdim etilgan bo‘lib, ilmiy tadqiqotlar va magistr/PhD ishlarida foydalanish uchun mo‘ljallangan.
Litsenziya

Ushbu loyiha ilmiy va ta’limiy maqsadlarda foydalanish uchun ochiqdir.

---

## ✅ ENDI NIMA QILAMIZ?

1️⃣ Shu README’ni joylab **commit + push** qilamiz  
2️⃣ GitHub sahifa **professional ko‘rinishga keladi**  
3️⃣ Appendix’dagi GitHub havola **to‘liq oqlanadi**

Agar xohlasangiz, keyingi bosqichda:
- 🔹 README’ni **Scopus reviewerlar uchun qisqartirilgan variant** qilamiz  
- 🔹 yoki **LICENSE** fayl qo‘shamiz  
- 🔹 yoki **Cover Letter** yozamiz  


