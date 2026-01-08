# Methodology

This document describes the theoretical background and methodology used in the Uzbek embedding research project.

## Embedding models

We experiment with multiple encoder models:
- Multilingual BERT (mBERT)
- XLM-RoBERTa (XLM-R)
- LaBSE
- LASER

Embeddings are extracted by mean-pooling transformer last hidden states, and optionally fine-tuned with masked language modeling on Uzbek corpora.

## Uzbek morphology

Uzbek is an agglutinative language with rich suffixation. We apply the following:
- Normalization of apostrophes and characters (o‘ → o', g‘ → g')
- Tokenization that preserves apostrophes and hyphens
- Stopword removal and simple rule-based stemming by suffix stripping

The preprocessing ensures that models see normalized surface forms, improving the quality of frequent word vectors and downstream similarity.
