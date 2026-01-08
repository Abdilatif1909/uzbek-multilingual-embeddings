#!/usr/bin/env python3
"""Simple training entrypoint used in research experiments.

Usage:
    python run_train.py --model mbert --input-file ../datasets/uz_corpus.txt --output-dir ../../backend/models/mbert_out
"""
import argparse
from pathlib import Path
from research.training.train_embeddings import (
    fine_tune_mbert,
    fine_tune_xlmr,
    fine_tune_labse,
    fine_tune_laser,
    get_transformer_embeddings,
    save_embeddings,
)


def read_lines(path: Path):
    if not path.exists():
        return ["Salom dunyo", "Men maktabga boraman"]
    return [l.strip() for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='mbert', help='model key: mbert/xlmr/labse/laser')
    parser.add_argument('--input-file', type=str, default='../../backend/datasets/sample.txt')
    parser.add_argument('--output-dir', type=str, default='../../backend/models/out')
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()

    texts = read_lines(Path(args.input_file))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.model.lower() in ('mbert', 'bert'):
        model_dir = fine_tune_mbert(texts, str(out), epochs=args.epochs)
    elif args.model.lower() in ('xlmr', 'xlm'):
        model_dir = fine_tune_xlmr(texts, str(out), epochs=args.epochs)
    elif args.model.lower() in ('labse',):
        model_dir = fine_tune_labse(texts, str(out), epochs=args.epochs)
    elif args.model.lower() in ('laser',):
        model_dir = fine_tune_laser(texts, str(out), epochs=args.epochs)
    else:
        model_dir = fine_tune_mbert(texts, str(out), epochs=args.epochs)

    # extract embeddings for a few sentences and save
    emb = get_transformer_embeddings(texts[:8], model_name='bert-base-multilingual-cased')
    save_embeddings(emb, 'backend/embeddings/sample_embeddings.npy')
    print('Saved embeddings to backend/embeddings/sample_embeddings.npy')


if __name__ == '__main__':
    main()
