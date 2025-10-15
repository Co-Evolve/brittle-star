import numpy as np
import umato
from sklearn.decomposition import PCA


def z_score(x: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    mu = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, keepdims=True)
    return (x - mu) / (sd + eps)


def pca_embedding(ganglion_states: np.ndarray, n_components: int = 2):
    T, A, D = ganglion_states.shape
    X = ganglion_states.reshape(T * A, D).astype(np.float32)

    X = z_score(X, axis=0)

    # PCA(2)
    pca = PCA(n_components=n_components, random_state=0)
    Y_pca = pca.fit_transform(X)

    return Y_pca


def umato_embedding(
    ganglion_states: np.ndarray,
    pre_pca_dim: int = 20,
    umato_neighbors: int = 15,
    umato_min_dist: float = 0.05,
    umato_hub_frac: float = 0.02,
    n_components=2,
) -> np.ndarray:
    T, A, D = ganglion_states.shape
    X = ganglion_states.reshape(T * A, D).astype(np.float32)

    X = z_score(X, axis=0)

    if pre_pca_dim and 0 < pre_pca_dim < D:
        X_low = PCA(n_components=pre_pca_dim, random_state=0).fit_transform(X)
    else:
        X_low = X

    N = X_low.shape[0]
    hub_num = max(200, int(umato_hub_frac * N))

    um = umato.UMATO(
        hub_num=hub_num,
        n_neighbors=umato_neighbors,
        min_dist=umato_min_dist,
        random_state=0,
        n_components=n_components,
    )
    Y_umato = um.fit_transform(X_low)

    return Y_umato
