import time
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import csv
import os

PLOT_ENERGY_RETENTION = True
PLOT_SPECTRAL_GAP = True
SAVE_FIGURES = True

SEARCH_RATIO = 0.30

ABSOLUTE_FLOOR = 1e-8
RELATIVE_FLOOR_RATIO = 1e-3

def load_graph(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    G = nx.Graph()
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            row = [c.strip() for c in row]
            try:
                u = int(float(row[0]))
                v = int(float(row[1]))
            except Exception:

                continue
            if u == v:
                continue
            if len(row) >= 3:
                try:
                    w = float(row[2])
                    G.add_edge(u, v, weight=w)
                except Exception:
                    G.add_edge(u, v)
            else:
                G.add_edge(u, v)

    print(f"Loaded {os.path.basename(file_path)}: n={G.number_of_nodes()}, m={G.number_of_edges()}")
    return G


def compute_spectrum_full(G):
    A = nx.adjacency_matrix(G).astype(np.float64)
    A_dense = A.toarray()

    eigenvalues, eigenvectors = np.linalg.eigh(A_dense)


    eig_magnitudes = np.abs(eigenvalues)
    idx = np.argsort(eig_magnitudes)[::-1]

    eigvals_abs_sorted = eig_magnitudes[idx]
    eigvecs_sorted = eigenvectors[:, idx]


    total_energy = np.sum(eigvals_abs_sorted ** 2)
    if total_energy > 0:
        cumulative_energy = np.cumsum(eigvals_abs_sorted ** 2)
        energy_ratio = cumulative_energy / total_energy
    else:
        energy_ratio = np.zeros_like(eigvals_abs_sorted)


    spectral_gaps = eigvals_abs_sorted[:-1] - eigvals_abs_sorted[1:]
    spectral_gaps = np.maximum(spectral_gaps, 0.0)

    return eigvals_abs_sorted, eigvecs_sorted, energy_ratio, spectral_gaps


def compute_reconstruction_error(eigvals_abs_sorted, k):
    total = np.sum(eigvals_abs_sorted ** 2)
    if total <= 0:
        return 0.0
    if k >= len(eigvals_abs_sorted):
        return 0.0
    truncated = np.sum(eigvals_abs_sorted[k:] ** 2)
    return np.sqrt(truncated / total)


def find_elbow_by_max_perpendicular_distance(x_vals, y_vals, search_ratio=0.30):
    x_vals = np.asarray(x_vals, dtype=float)
    y_vals = np.asarray(y_vals, dtype=float)
    n_pts = len(y_vals)

    if n_pts < 3:
        return None

    max_search_idx = int(n_pts * search_ratio)
    if max_search_idx < 3:
        max_search_idx = n_pts

    x1, y1 = x_vals[0], y_vals[0]
    x2, y2 = x_vals[-1], y_vals[-1]
    base = np.hypot(x2 - x1, y2 - y1)
    if base <= 0:
        return None

    distances = []
    for j in range(max_search_idx):
        x0, y0 = x_vals[j], y_vals[j]
        cross = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
        distances.append(cross / base)

    idx_elbow = int(np.argmax(distances))
    return idx_elbow, distances[idx_elbow]


if __name__ == '__main__':
    dataset_info = {
        "Email": "email.csv",
        "NetSci": "networkScience.csv",
        "Moreno": "moreno_names_names.csv",
        "Hamsterster": "soc-hamsterster.csv",
        "ca-GrQc": "ca-GrQc.csv",
        "US power grid": "opsahl-powergrid.csv",
        "p2p": "p2p.csv",
        "CA-HepTh": "CA-HepTh.csv"
    }

    eigvals_dict = {}
    eigvecs_dict = {}
    energy_dict = {}
    gap_dict = {}
    recon_error_dict = {}


    for name, path in dataset_info.items():
        print(f"\n>>> Processing dataset: {name}")
        start = time.process_time()
        G_cur = load_graph(path)
        eigvals, eigvecs, energy_ratio, spectral_gaps = compute_spectrum_full(G_cur)

        eigvals_dict[name] = eigvals
        eigvecs_dict[name] = eigvecs
        energy_dict[name] = energy_ratio
        gap_dict[name] = spectral_gaps

        print("time running:", time.process_time() - start)
        print(f"  top-|lambda| values: {eigvals[:5]}")


        n_nodes = G_cur.number_of_nodes()
        max_k = min(int(0.2 * n_nodes) + 1, n_nodes)
        k_values = np.arange(1, max_k + 1)
        errors = [compute_reconstruction_error(eigvals, k) for k in k_values]
        recon_error_dict[name] = (k_values, errors)


    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.facecolor": "#F9F9F9",
        "grid.color": "#CCCCCC",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "legend.frameon": False
    })

    color_energy = "#1f77b4"
    color_90 = "#ff7f0e"
    color_95 = "#2ca02c"
    color_gap = "#9467bd"

    n_datasets = len(dataset_info)
    n_cols = 4
    n_rows = int(np.ceil(n_datasets / n_cols))
    n_rows = max(n_rows, 1)


    if PLOT_ENERGY_RETENTION:
        fig1, axes1 = plt.subplots(n_rows, n_cols, figsize=(11.5, 2.8 * n_rows), squeeze=False)
        axes1 = axes1.flatten()

        for i, (name, path) in enumerate(dataset_info.items()):
            ax = axes1[i]
            energy = energy_dict[name]
            k_vals = np.arange(1, len(energy) + 1)
            n_nodes = len(eigvals_dict[name])

            ax.plot(k_vals, energy,
                    color=color_energy,
                    linewidth=1.8,
                    marker='^',
                    markevery=max(1, len(energy) // 80),
                    markersize=5,
                    markerfacecolor='white',
                    markeredgecolor=color_energy,
                    label='Energy Retention')

            ax.axhline(0.90, color=color_90, linestyle='--', linewidth=1.2,
                       label='90% Energy' if i == 0 else None)
            ax.axhline(0.95, color=color_95, linestyle='--', linewidth=1.2,
                       label='95% Energy' if i == 0 else None)


            elbow_result = find_elbow_by_max_perpendicular_distance(
                k_vals, energy, search_ratio=SEARCH_RATIO
            )
            if elbow_result is not None:
                idx_elbow, _ = elbow_result
                elbow_x = k_vals[idx_elbow]
                elbow_y = energy[idx_elbow]
                percent = (elbow_x / n_nodes) * 100

                ax.axvline(x=elbow_x, color='gray', linestyle='--', linewidth=1.0,
                           label='Elbow point' if i == 0 else None)
                ax.text(elbow_x + 0.02 * n_nodes,
                        min(elbow_y + 0.03, 0.98),
                        f'{percent:.1f}%',
                        fontsize=8,
                        color='gray',
                        ha='left',
                        va='bottom',
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='white',
                                  edgecolor='none'))

            ax.set_xlabel("Eigenvalue Index")
            if i % n_cols == 0:
                ax.set_ylabel("Energy Retention Ratio")
            ax.set_title(name)
            ax.set_xlim(left=1)
            ax.set_ylim(0, 1.02)
            ax.grid(True, linestyle='--', alpha=0.3)
            if i == 0:
                ax.legend(fontsize=9, loc='lower right')

        for j in range(n_datasets, len(axes1)):
            axes1[j].set_visible(False)

        # plt.show()


    if PLOT_SPECTRAL_GAP:
        fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(11.5, 2.8 * n_rows), squeeze=False)
        axes2 = axes2.flatten()

        for i, (name, path) in enumerate(dataset_info.items()):
            ax = axes2[i]


            raw_gaps = np.asarray(gap_dict[name], dtype=float)
            raw_gaps = np.maximum(raw_gaps, 0.0)

            gap_idx = np.arange(1, len(raw_gaps) + 1)
            n_nodes = len(eigvals_dict[name])

            positive_gaps = raw_gaps[raw_gaps > 0]
            if len(positive_gaps) == 0:
                ax.set_title(name)
                ax.text(0.5, 0.5, "No positive spectral gaps",
                        ha='center', va='center', transform=ax.transAxes)
                continue

            gap_max = float(np.max(positive_gaps))

            y_floor = max(ABSOLUTE_FLOOR, gap_max * RELATIVE_FLOOR_RATIO)
            if y_floor >= gap_max:
                y_floor = max(gap_max * 1e-6, np.finfo(float).tiny)

            gaps_plot = np.where(raw_gaps < y_floor, y_floor, raw_gaps)
            mark_every = max(1, len(gaps_plot) // 80)

            ax.plot(gap_idx, gaps_plot,
                    marker='o',
                    markevery=mark_every,
                    markerfacecolor='white',
                    markersize=5,
                    color=color_gap,
                    linewidth=1.5,
                    label='Spectral Gap')

            ax.set_yscale('log')
            ax.set_ylim(y_floor, gap_max * 2.0)


            y_vals_log = np.log10(gaps_plot)
            elbow_result = find_elbow_by_max_perpendicular_distance(
                gap_idx, y_vals_log, search_ratio=SEARCH_RATIO
            )
            if elbow_result is not None:
                idx_elbow, _ = elbow_result
                elbow_x = gap_idx[idx_elbow]
                elbow_y = gaps_plot[idx_elbow]
                percent = (elbow_x / n_nodes) * 100

                ax.axvline(x=elbow_x,
                           color='gray',
                           linestyle='--',
                           linewidth=1.0,
                           label='Elbow point' if i == 0 else None)

                text_y = min(elbow_y * 1.6, gap_max * 1.4)
                ax.text(elbow_x + 0.02 * n_nodes,
                        text_y,
                        f'{percent:.1f}%',
                        fontsize=8,
                        color='gray',
                        ha='left',
                        va='bottom',
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='white',
                                  edgecolor='none'))

            ax.set_xlabel("Eigenvalue Index")
            if i % n_cols == 0:
                ax.set_ylabel("Spectral Gap")
            ax.set_title(name)
            ax.set_xlim(left=1)
            ax.grid(True, linestyle='--', alpha=0.2, which='both')
            if i == 0:
                ax.legend(fontsize=9, loc='upper right')

        for j in range(n_datasets, len(axes2)):
            axes2[j].set_visible(False)

        # plt.show()
