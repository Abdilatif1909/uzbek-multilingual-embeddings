import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from typing import Iterable, Optional


def plot_tsne(embeddings: Iterable, labels: Optional[Iterable] = None, title: str = "TSNE Visualization") -> plt.Figure:
    arr = np.array(embeddings)
    tsne = TSNE(n_components=2, random_state=42)
    proj = tsne.fit_transform(arr)
    fig, ax = plt.subplots(figsize=(6, 4))
    if labels is None:
        ax.scatter(proj[:, 0], proj[:, 1], s=20)
    else:
        sns.scatterplot(x=proj[:, 0], y=proj[:, 1], hue=labels, palette="tab10", ax=ax)
    ax.set_title(title)
    return fig


def plot_pca(embeddings: Iterable, labels: Optional[Iterable] = None, title: str = "PCA Visualization") -> plt.Figure:
    arr = np.array(embeddings)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(arr)
    fig, ax = plt.subplots(figsize=(6, 4))
    if labels is None:
        ax.scatter(proj[:, 0], proj[:, 1], s=20)
    else:
        sns.scatterplot(x=proj[:, 0], y=proj[:, 1], hue=labels, palette="tab10", ax=ax)
    ax.set_title(title)
    return fig
