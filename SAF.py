def SAF_spectral_matrix(G, k_eigs=50):
    """
    Compute the SAF spectral matrix Q and eigenvectors for embeddings.

    Selects full or truncated spectral decomposition based on network size.
    Performs secondary normalization to mitigate the dominance of high-centrality nodes.

    Args:
        G: networkx graph
        k_eigs: number of eigenvalues/vectors to retain for large networks

    Returns:
        Q: normalized spectral matrix
        eigenvectors: eigenvector matrix
    """
    A = nx.adjacency_matrix(G).toarray().astype(np.float64)
    n = G.number_of_nodes()

    # Choose decomposition method based on network size
    if n > 1000:
        eigenvalues, eigenvectors = eigsh(A, k=min(k_eigs, n - 1), which='LM')
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(A)

    # Construct the quadratic normalized Q matrix
    Q = np.zeros((n, n))
    for j in range(len(eigenvalues)):
        v_j = eigenvectors[:, j]
        Q += np.outer(v_j ** 2, v_j ** 2)

    # Row normalization
    row_sums = Q.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    Q = Q / row_sums

    # Column normalization
    col_sums = Q.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1
    Q = Q / col_sums

    print(f"Q matrix min: {Q.min()}, max: {Q.max()}")
    return Q, eigenvectors


def SAF_adaptive_fusion_matrix(G, Q, embeddings, sigma=1.0):
    """
    Compute the SAF adaptive fusion matrix S.

    Combines global spectral similarity (Q) and local higher-order neighborhood
    information (via Gaussian kernel) with adaptive weighting based on common neighbors.

    Args:
        G: networkx graph
        Q: normalized spectral matrix
        embeddings: eigenvector embeddings from SAF_spectral_matrix
        sigma: Gaussian kernel bandwidth

    Returns:
        S: link score matrix combining global and local information
    """
    nodes = list(G.nodes())
    n = len(nodes)
    A = nx.adjacency_matrix(G).toarray()

    # Compute the common neighbors count matrix
    common_neighbors_count = A.dot(A)
    np.fill_diagonal(common_neighbors_count, 0)
    common_neighbors_count[A > 0] = 0  # Only for non-edges

    # Precompute Gaussian kernel
    sq_norms = np.sum(embeddings ** 2, axis=1)
    dot = embeddings @ embeddings.T
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * dot
    K = np.exp(-dist_sq / (2 * sigma ** 2))

    # Adaptive fusion of Q and K
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            num_common = common_neighbors_count[i, j]
            alpha = 1 - np.log(num_common + 1) / np.log(n) if n > 1 else 1.0
            score = alpha * Q[i, j] + (1 - alpha) * K[i, j]
            S[i, j] = S[j, i] = score

    print(f"S_QMDP min: {S.min()}, max: {S.max()}")
    return S
