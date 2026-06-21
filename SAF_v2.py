import time
import os
import gc
import random
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from node2vec import Node2Vec
from sklearn.preprocessing import normalize
from sklearn.cluster import SpectralClustering
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_graph(file_path):
    G = nx.Graph()
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    u, v = int(parts[0]), int(parts[1])
                    G.add_edge(u, v)
                elif len(parts) == 3:
                    u, v = int(parts[0]), int(parts[1])
                    t = float(parts[2])
                    G.add_edge(u, v, timestamp=t)
    except FileNotFoundError:
        print(f"Error: file {file_path} does not exist!")
        raise
    return G

def preprocess_graph(G, test_ratio=0.2, seed=42):
    edges = list(G.edges())
    train_edges, test_edges = train_test_split(edges, test_size=test_ratio, random_state=seed)
    G_train = nx.Graph()
    G_train.add_nodes_from(G.nodes())
    G_train.add_edges_from(train_edges)

    non_edges = []
    nodes = list(G.nodes())
    attempts = 0
    max_attempts = 10000
    while len(non_edges) < len(test_edges) and attempts < max_attempts:
        u, v = random.sample(nodes, 2)
        if u != v and not G.has_edge(u, v) and (u, v) not in non_edges and (v, u) not in non_edges:
            non_edges.append((u, v))
        attempts += 1
    if len(non_edges) < len(test_edges):
        print("Warning: not enough non-existing edges were generated; using the generated edges.")

    edge_labels = {tuple(sorted((u, v))): 1 for u, v in test_edges}
    edge_labels.update({tuple(sorted((u, v))): 0 for u, v in non_edges})
    return G_train, test_edges, non_edges, edge_labels

def graph_to_csr(G, nodes):
    if hasattr(nx, "to_scipy_sparse_array"):
        return nx.to_scipy_sparse_array(
            G, nodelist=nodes, dtype=np.float64, format="csr"
        )
    if hasattr(nx, "to_scipy_sparse_matrix"):
        return nx.to_scipy_sparse_matrix(
            G, nodelist=nodes, dtype=np.float64, format="csr"
        )
    raise AttributeError(
        "The current NetworkX version provides neither to_scipy_sparse_array nor to_scipy_sparse_matrix."
    )

def _top_eigenvectors_dense(A_sparse, k_eigs=None):
    A_dense = A_sparse.toarray()
    all_eigenvalues, all_eigenvectors = np.linalg.eigh(A_dense)
    idx = np.argsort(all_eigenvalues)[::-1]
    if k_eigs is not None:
        idx = idx[:k_eigs]
    return all_eigenvalues[idx], all_eigenvectors[:, idx], "dense_eigh"

def _top_eigenvectors_sparse_safe(
    A_sparse,
    k_eigs,
    seed=42,
    eigsh_tol=1e-4,
    eigsh_maxiter=None,
):
    n = A_sparse.shape[0]
    k_eigs = int(k_eigs)
    if k_eigs <= 0:
        raise ValueError("k_eigs must be a positive integer.")
    if k_eigs >= n:
        k_eigs = n - 1
    if k_eigs >= n - 1:
        raise ValueError(f"Sparse eigsh is not suitable when k is close to n: n={n}, k={k_eigs}")

    if eigsh_maxiter is None:
        eigsh_maxiter = max(50000, 50 * n)

    rng = np.random.RandomState(seed)
    v0 = rng.normal(size=n).astype(np.float64)
    v0_norm = np.linalg.norm(v0)
    if v0_norm == 0:
        v0 = np.ones(n, dtype=np.float64) / np.sqrt(n)
    else:
        v0 /= v0_norm

    base_ncv = min(n - 1, max(2 * k_eigs + 1, 100))
    retry_ncv = min(n - 1, max(4 * k_eigs + 1, 160))

    attempts = [
        {"which": "LA", "tol": eigsh_tol, "maxiter": eigsh_maxiter, "ncv": base_ncv},
        {"which": "LA", "tol": max(eigsh_tol, 1e-3), "maxiter": max(2 * eigsh_maxiter, 100000), "ncv": retry_ncv},
        {"which": "LM", "tol": max(eigsh_tol, 1e-3), "maxiter": max(2 * eigsh_maxiter, 100000), "ncv": retry_ncv},
    ]

    last_error = None
    for attempt_id, params in enumerate(attempts, start=1):
        try:
            eigenvalues, eigenvectors = eigsh(
                A_sparse,
                k=k_eigs,
                which=params["which"],
                tol=params["tol"],
                maxiter=params["maxiter"],
                ncv=params["ncv"],
                v0=v0,
            )
            idx = np.argsort(eigenvalues)[::-1]
            return eigenvalues[idx], eigenvectors[:, idx], "eigsh"
        except Exception as e:
            last_error = e
            print(
                f"[WARN] eigsh failed: attempt={attempt_id}, "
                f"n={n}, k={k_eigs}, which={params['which']}, "
                f"tol={params['tol']}, maxiter={params['maxiter']}, "
                f"ncv={params['ncv']}, error={repr(e)}",
                flush=True,
            )

    raise RuntimeError(
        f"eigsh failed after retries: n={n}, k={k_eigs}, last_error={repr(last_error)}"
    )

def compute_mixing_matrix(
    G,
    k_eigs=None,
    threshold=1000,
    eigsh_tol=1e-4,
    eigsh_maxiter=None,
    nodes=None,
    seed=42,
    dense_fallback_threshold=6000,
):
    if nodes is None:
        nodes = list(G.nodes())
    else:
        nodes = list(nodes)

    n = len(nodes)
    if n == 0:
        return np.empty((0, 0)), np.empty((0, 0))
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64), np.ones((1, 1), dtype=np.float64)

    A_sparse = graph_to_csr(G, nodes)

    if k_eigs is None:
        _, eigenvectors, solver_used = _top_eigenvectors_dense(A_sparse, k_eigs=None)
    else:
        k_eigs = min(max(int(k_eigs), 1), n - 1)

        use_dense_directly = (
            n <= threshold
            or (n <= dense_fallback_threshold and k_eigs > max(300, int(0.15 * n)))
        )

        if use_dense_directly:
            _, eigenvectors, solver_used = _top_eigenvectors_dense(A_sparse, k_eigs=k_eigs)
        else:
            try:
                _, eigenvectors, solver_used = _top_eigenvectors_sparse_safe(
                    A_sparse,
                    k_eigs=k_eigs,
                    seed=seed,
                    eigsh_tol=eigsh_tol,
                    eigsh_maxiter=eigsh_maxiter,
                )
            except Exception as e:
                if n <= dense_fallback_threshold:
                    print(
                        f"[WARN] sparse eigsh fallback to dense eigh: n={n}, "
                        f"k={k_eigs}, error={repr(e)}",
                        flush=True,
                    )
                    _, eigenvectors, solver_used = _top_eigenvectors_dense(A_sparse, k_eigs=k_eigs)
                else:
                    raise

    V2 = eigenvectors ** 2
    Q = V2 @ V2.T

    row_sums = Q.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    Q = Q / row_sums

    col_sums = Q.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    Q = Q / col_sums

    return np.nan_to_num(Q, copy=False), eigenvectors

def compute_QMDP_matrix(G, Q, embeddings, sigma=1.0, mode='adaptive', nodes=None):
    if nodes is None:
        nodes = list(G.nodes())
    else:
        nodes = list(nodes)

    n = len(nodes)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    if sigma <= 0:
        raise ValueError("sigma must be greater than 0.")

    A_sparse = graph_to_csr(G, nodes)

    common_neighbors_count = (A_sparse @ A_sparse).toarray()
    np.fill_diagonal(common_neighbors_count, 0.0)
    edge_rows, edge_cols = A_sparse.nonzero()
    common_neighbors_count[edge_rows, edge_cols] = 0.0

    sq_norms = np.sum(embeddings ** 2, axis=1)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (embeddings @ embeddings.T)
    dist_sq = np.maximum(dist_sq, 0.0)
    K = np.exp(-dist_sq / (2.0 * sigma ** 2))

    if mode == 'adaptive':
        log_n = np.log(max(n, 2))
        alpha = 1.0 - np.log1p(common_neighbors_count) / log_n
        alpha = np.clip(alpha, 0.0, 1.0)
    elif mode == 'fixed':
        alpha = np.full((n, n), 0.5, dtype=np.float64)
    elif mode == 'no_adaptive':
        alpha = np.ones((n, n), dtype=np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    S = alpha * Q + (1.0 - alpha) * K
    S = (S + S.T) / 2.0
    np.fill_diagonal(S, 0.0)
    return np.nan_to_num(S, copy=False)

def evaluate_predictions(G, scores, edge_labels, node_idx, matrix_mode=True):
    nodes = list(G.nodes())
    y_true, y_score = [], []

    if matrix_mode:
        for edge, label in edge_labels.items():
            u, v = edge
            if u not in node_idx or v not in node_idx:
                continue
            i, j = node_idx[u], node_idx[v]
            y_true.append(label)
            y_score.append(scores[i, j])

    if not y_true or not y_score:
        return {'AUROC': 0, 'AUPR': 0, 'Recall@k': 0}

    auroc = roc_auc_score(y_true, y_score)
    avg_precision = average_precision_score(y_true, y_score)

    positive_edges = {
        tuple(sorted(edge))
        for edge, label in edge_labels.items()
        if label == 1
    }
    k = len(positive_edges)

    recall_at_k = 0

    if matrix_mode and k > 0:
        n = len(nodes)

        A = nx.adjacency_matrix(G, nodelist=nodes).toarray()

        rows, cols = np.triu_indices(n, k=1)

        candidate_mask = (A[rows, cols] == 0)
        cand_rows = rows[candidate_mask]
        cand_cols = cols[candidate_mask]

        if len(cand_rows) > 0:
            candidate_scores = scores[cand_rows, cand_cols]

            top_k = min(k, len(candidate_scores))
            top_idx = np.argsort(-candidate_scores)[:top_k]

            predicted_edges = {
                tuple(sorted((nodes[cand_rows[idx]], nodes[cand_cols[idx]])))
                for idx in top_idx
            }

            true_positives = len(predicted_edges & positive_edges)
            recall_at_k = true_positives / k

    return {
        'AUROC': auroc,
        'AUPR': avg_precision,
        'Recall@k': recall_at_k
    }

def compute_and_evaluate_one_method(method_name, G_train, edge_labels, seed=42):
    start_time = time.time()
    try:
        np.random.seed(seed)
        random.seed(seed)

        nodes = list(G_train.nodes())
        node_idx = {node: i for i, node in enumerate(nodes)}

        if method_name == 'SAF':
            n_nodes = G_train.number_of_nodes()
            k_eigs = max(1, int(0.05 * n_nodes))
            Q, embeddings = compute_mixing_matrix(G_train, k_eigs=k_eigs, nodes=nodes, seed=seed)
            scores = compute_QMDP_matrix(G_train, Q, embeddings, sigma=1.0, nodes=nodes)
            
        else:
            raise ValueError(f"Unknown method: {method_name}")

        metrics = evaluate_predictions(G_train, scores, edge_labels, node_idx, matrix_mode=True)
        elapsed = time.time() - start_time

        try:
            del scores
        except UnboundLocalError:
            pass
        gc.collect()

        return method_name, metrics, elapsed, ""

    except Exception as e:
        elapsed = time.time() - start_time
        err_msg = repr(e)
        err_trace = traceback.format_exc()
        metrics = {'AUROC': np.nan, 'AUPR': np.nan, 'Recall@k': np.nan}
        return method_name, metrics, elapsed, err_msg + "\n" + err_trace

def run_methods_on_same_training_graph(
    G_train,
    edge_labels,
    method_list,
    max_method_workers=3,
    parallel_backend="thread",
    seed=42,
):
    if max_method_workers is None or max_method_workers <= 1:
        results = {}
        for method_name in method_list:
            print(f"    Computing and evaluating {method_name:10} ... ", end="", flush=True)
            name, metrics, elapsed, error = compute_and_evaluate_one_method(
                method_name, G_train, edge_labels, seed=seed
            )
            results[name] = {"metrics": metrics, "time": elapsed, "error": error}
            if error:
                print(f"Failed | time={elapsed:.2f}s | error={error.splitlines()[0]}", flush=True)
            else:
                print(
                    f"AUC={metrics['AUROC']:.4f} | "
                    f"AP={metrics['AUPR']:.4f} | "
                    f"R@k={metrics['Recall@k']:.4f} | "
                    f"time={elapsed:.2f}s",
                    flush=True,
                )
        return results

    if parallel_backend == "process":
        executor_cls = ProcessPoolExecutor
    elif parallel_backend == "thread":
        executor_cls = ThreadPoolExecutor
    else:
        raise ValueError("parallel_backend must be either 'thread' or 'process'.")

    results = {}
    with executor_cls(max_workers=max_method_workers) as executor:
        futures = {
            executor.submit(
                compute_and_evaluate_one_method,
                method_name,
                G_train,
                edge_labels,
                seed,
            ): method_name
            for method_name in method_list
        }

        for future in as_completed(futures):
            method_name = futures[future]
            try:
                name, metrics, elapsed, error = future.result()
            except Exception as e:
                name = method_name
                elapsed = np.nan
                error = repr(e) + "\n" + traceback.format_exc()
                metrics = {'AUROC': np.nan, 'AUPR': np.nan, 'Recall@k': np.nan}

            results[name] = {"metrics": metrics, "time": elapsed, "error": error}
            if error:
                print(f"    → {name:10} Failed | time={elapsed:.2f}s | error={error.splitlines()[0]}", flush=True)
            else:
                print(
                    f"    → {name:10} completed | "
                    f"AUC={metrics['AUROC']:.4f} | "
                    f"AP={metrics['AUPR']:.4f} | "
                    f"R@k={metrics['Recall@k']:.4f} | "
                    f"time={elapsed:.2f}s",
                    flush=True,
                )

    return results

def save_12_result_tables(auc_df, ap_df, recall_df, test_ratios, output_dir="comparative_results"):
    output_dir = Path(output_dir)
    table_dir = output_dir / "tables_12_metric_train_ratio"
    table_dir.mkdir(parents=True, exist_ok=True)

    metric_sources = {
        "AUROC": auc_df,
        "AUPR": ap_df,
        "Recall_at_k": recall_df,
    }

    excel_path = table_dir / "comparison_12_tables_by_metric_train_ratio.xlsx"
    written_tables = []

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for metric_name, metric_df in metric_sources.items():
            for test_ratio in test_ratios:
                train_ratio = 1.0 - test_ratio
                train_pct = int(round(train_ratio * 100))
                sheet_name = f"{metric_name}_train_{train_pct}pct"

                sheet_name = sheet_name.replace("AUPR", "AP").replace("Recall_at_k", "Recall")[:31]

                table = metric_df.xs(test_ratio, level='Test_Ratio').copy()
                table.index.name = "Dataset"
                table.columns.name = "Method"
                table = table.round(4)

                table.to_excel(writer, sheet_name=sheet_name)

                csv_path = table_dir / f"{sheet_name}.csv"
                table.to_csv(csv_path, encoding="utf-8-sig")
                written_tables.append((sheet_name, csv_path))

    return excel_path, written_tables

def run_comparative_link_prediction(
    max_method_workers=3,
    parallel_backend="thread",
    output_dir="comparative_results",
):
    datasets = {
        "Email": r"email.csv",
        "NetSci": r"networkScience.csv",
        "Moreno": r"moreno_names_names.csv",
        "Hamsterster": r"soc-hamsterster.csv",
        "ca-GrQc": r"ca-GrQc.csv",
        "US power grid": r"opsahl-powergrid.csv",
        "p2p": r"p2p.csv",
        "CA-HepTh": r"CA-HepTh.csv"
    }

    test_ratios = [0.1, 0.2, 0.3, 0.4]
    method_list = ['SAF']

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index = pd.MultiIndex.from_product([list(datasets.keys()), test_ratios],
                                       names=['Dataset', 'Test_Ratio'])
    auc_df = pd.DataFrame(index=index, columns=method_list, dtype=float)
    ap_df = pd.DataFrame(index=index, columns=method_list, dtype=float)
    recall_df = pd.DataFrame(index=index, columns=method_list, dtype=float)
    method_time_df = pd.DataFrame(index=index, columns=method_list, dtype=float)

    total_runs = len(datasets) * len(test_ratios)
    run_count = 0

    for ds_name, file_path in datasets.items():
        print(f"\n{'='*90}")
        print(f"Processing dataset: {ds_name} (path: {file_path})")
        G_full = load_graph(file_path)
        print(f"  Graph size -> nodes: {G_full.number_of_nodes():,} | edges: {G_full.number_of_edges():,}")
        print(f"{'='*90}")

        for test_ratio in test_ratios:
            run_count += 1
            train_ratio = 1.0 - test_ratio
            print(f"  [{run_count}/{total_runs}] train ratio = {train_ratio:.1f} | test ratio = {test_ratio:.1f}")

            G_train, test_edges, non_edges, edge_labels = preprocess_graph(G_full, test_ratio=test_ratio, seed=42)
            print(
                f"    Training graph size -> nodes: {G_train.number_of_nodes():,} | "
                f"edges: {G_train.number_of_edges():,} | "
                f"evaluation edges: {len(edge_labels):,}",
                flush=True,
            )

            print(
                f"    Starting parallel baseline runs: backend={parallel_backend}, "
                f"max_method_workers={max_method_workers}",
                flush=True,
            )
            parallel_results = run_methods_on_same_training_graph(
                G_train=G_train,
                edge_labels=edge_labels,
                method_list=method_list,
                max_method_workers=max_method_workers,
                parallel_backend=parallel_backend,
                seed=42,
            )

            for method_name in method_list:
                result = parallel_results.get(method_name)
                if result is None:
                    continue
                metrics = result["metrics"]
                auc_df.loc[(ds_name, test_ratio), method_name] = metrics['AUROC']
                ap_df.loc[(ds_name, test_ratio), method_name] = metrics['AUPR']
                recall_df.loc[(ds_name, test_ratio), method_name] = metrics['Recall@k']
                method_time_df.loc[(ds_name, test_ratio), method_name] = result["time"]

            gc.collect()

    save_12_result_tables(auc_df, ap_df, recall_df, test_ratios, output_dir=output_dir)

    auc_df.round(4).to_csv(output_dir / "all_AUROC_multiindex.csv", encoding="utf-8-sig")
    ap_df.round(4).to_csv(output_dir / "all_AUPR_multiindex.csv", encoding="utf-8-sig")
    recall_df.round(4).to_csv(output_dir / "all_Recall_at_k_multiindex.csv", encoding="utf-8-sig")
    method_time_df.round(4).to_csv(output_dir / "all_method_runtime_seconds.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    start_time = time.time()
    run_comparative_link_prediction(
        max_method_workers=1,
        parallel_backend="thread",
        output_dir="comparative_results",
    )
    print(f"\nTotal running time: {time.time() - start_time:.1f} seconds")
