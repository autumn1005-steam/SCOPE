import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from concurrent.futures import ProcessPoolExecutor


def make(d):
    x = pd.read_csv("results/features.csv")
    x = x[x.dataset == d].sort_values(["method", "ratio", "seed", "index"]).reset_index(drop=True)
    assert all(k == 384 for m, k in x.method.value_counts().items() if m != "Reference")
    assert not x.duplicated(["method", "ratio", "seed", "index"]).any()
    f = StandardScaler().fit_transform(x.iloc[:, 5:])
    assert f.shape[1] == 13
    x[["PC1", "PC2"]] = PCA(n_components=2, svd_solver="full").fit_transform(f)
    x[["TS1", "TS2"]] = TSNE(
        n_components=2,
        random_state=42,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        max_iter=1500,
        n_jobs=1,
    ).fit_transform(f)
    assert np.isfinite(x.iloc[:, 5:]).all().all()
    print(d, len(x), flush=True)
    return x


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        x = pd.concat(ex.map(make, ["AIDS", "DHFR", "FRANKENSTEIN", "MSRC_21C", "PTC_FR"]))
    assert len(x) == 17454
    x.to_csv("results/embedding.csv", index=False)
