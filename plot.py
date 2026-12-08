import csv
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

MATRIX_ORDER = ["add20", "bcsstk21", "memplus", "thermal2"]
MATRIX_LABELS = {
    "add20": "add20\n(2,4k | 17k NNZ)",
    "bcsstk21": "bcsstk21\n(3,6k | 27k NNZ)",
    "memplus": "memplus\n(17,8k | 126k NNZ)",
    "thermal2": "thermal2\n(1,23M | 8,58M NNZ)",
}
MATRIX_SHORT = {
    "add20": "add20",
    "bcsstk21": "bcsstk21",
    "memplus": "memplus",
    "thermal2": "thermal2 (155k)",
}

COLORS = {
    "seq": "#4C566A",
    "mpi_omp": "#2E86AB",
    "omp_gpu": "#F18F01",
    "cuda": "#2A9D8F",
    "comm": "#E63946",
    "comp": "#2E86AB",
    "transfer": "#E76F51",
    "ideal": "#888888",
}



def setup_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.framealpha": 0.9,
    })

def matrix_key(path):
    return os.path.splitext(os.path.basename(path))[0]

def load_csv_rows(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["matriz_key"] = matrix_key(row["matriz"])
            row["dimensao"] = int(row["dimensao"])
            row["nnz"] = int(row["nnz"])
            row["processos_mpi"] = int(row["processos_mpi"])
            row["threads_omp"] = int(row["threads_omp"])
            row["iteracoes"] = int(row["iteracoes"])
            row["max_iter"] = int(row["max_iter"])
            row["tempo_io_csr_s"] = float(row["tempo_io_csr_s"])
            row["tempo_transferencia_s"] = float(row["tempo_transferencia_s"])
            row["tempo_comunicacao_s"] = float(row["tempo_comunicacao_s"])
            row["tempo_solver_s"] = float(row["tempo_solver_s"])
            row["tempo_total_s"] = float(row["tempo_total_s"])
            row["tempo_medio_iter_ms"] = float(row["tempo_medio_iter_ms"])
            row["mflops"] = float(row["mflops"])
            row["residuo_ax_b_inf"] = float(row["residuo_ax_b_inf"])
            row["cores"] = row["processos_mpi"] * row["threads_omp"]
            row["cfg"] = f"{row['processos_mpi']}x{row['threads_omp']}"
            rows.append(row)
    return rows

def latest_by_matrix(rows, target_iters=None):
    selected = {}
    for r in rows:
        key = r["matriz_key"]
        if target_iters and key in target_iters and r["iteracoes"] != target_iters[key]:
            continue
        selected[key] = r
    return selected

def best_mpi_by_matrix(mpi_rows, target_iters=None):
    best = {}
    for r in mpi_rows:
        key = r["matriz_key"]
        if target_iters and key in target_iters and r["iteracoes"] != target_iters[key]:
            continue
        if key not in best or r["tempo_solver_s"] < best[key]["tempo_solver_s"]:
            best[key] = r
    return best

def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=8, y_offset=3, rotation=0):
    for bar in bars:
        h = bar.get_height()
        if h <= 0 or not np.isfinite(h):
            continue
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=rotation,
        )

def plot_tempo_e_throughput(seq, mpi_best, omp_gpu, cuda):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(MATRIX_ORDER))
    w = 0.2

    t_seq = [seq[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    t_mpi = [mpi_best[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    t_omp = [omp_gpu[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    t_cud = [cuda[m]["tempo_solver_s"] for m in MATRIX_ORDER]

    b1 = ax1.bar(x - 1.5 * w, t_seq, w, label="Sequencial (1 core)", color=COLORS["seq"])
    b2 = ax1.bar(x - 0.5 * w, t_mpi, w, label="MPI+OpenMP (melhor config)", color=COLORS["mpi_omp"])
    b3 = ax1.bar(x + 0.5 * w, t_omp, w, label="OpenMP GPU (A100)", color=COLORS["omp_gpu"])
    b4 = ax1.bar(x + 1.5 * w, t_cud, w, label="CUDA Nativo (A100)", color=COLORS["cuda"])

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MATRIX_LABELS[m] for m in MATRIX_ORDER], fontsize=9)
    ax1.set_ylabel("Tempo do Solver (s) — escala log")
    ax1.set_title("Tempo de Execução por Paradigma")
    ax1.set_ylim(0.3, max(t_seq) * 4.5)
    ax1.legend(loc="upper left", fontsize=8)
    for bars in (b1, b2, b3, b4):
        annotate_bars(ax1, bars, fmt="{:.1f}", fontsize=7.5, y_offset=2, rotation=45)

    mf_seq = [seq[m]["mflops"] for m in MATRIX_ORDER]
    mf_mpi = [mpi_best[m]["mflops"] for m in MATRIX_ORDER]
    mf_omp = [omp_gpu[m]["mflops"] for m in MATRIX_ORDER]
    mf_cud = [cuda[m]["mflops"] for m in MATRIX_ORDER]

    c1 = ax2.bar(x - 1.5 * w, mf_seq, w, label="Sequencial", color=COLORS["seq"])
    c2 = ax2.bar(x - 0.5 * w, mf_mpi, w, label="MPI+OpenMP (melhor)", color=COLORS["mpi_omp"])
    c3 = ax2.bar(x + 0.5 * w, mf_omp, w, label="OpenMP GPU", color=COLORS["omp_gpu"])
    c4 = ax2.bar(x + 1.5 * w, mf_cud, w, label="CUDA Nativo", color=COLORS["cuda"])

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MATRIX_LABELS[m] for m in MATRIX_ORDER], fontsize=9)
    ax2.set_ylabel("Throughput (MFlops/s) — escala log")
    ax2.set_title("Vazão Computacional Estimada (MFlops/s)")
    ax2.set_ylim(200, max(mf_cud) * 4.5)
    ax2.legend(loc="upper left", fontsize=8)
    for bars in (c1, c2, c3, c4):
        annotate_bars(ax2, bars, fmt="{:.0f}", fontsize=7.5, y_offset=2, rotation=45)

    fig.suptitle("Comparativo Geral de Desempenho — Método de Gauss-Jacobi (BSP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_tempo_execucao_comparativo.png"))
    plt.close(fig)

def plot_speedup_global(seq, mpi_best, omp_gpu, cuda):
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(MATRIX_ORDER))
    w = 0.25

    s_mpi = [seq[m]["tempo_solver_s"] / mpi_best[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    s_omp = [seq[m]["tempo_solver_s"] / omp_gpu[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    s_cud = [seq[m]["tempo_solver_s"] / cuda[m]["tempo_solver_s"] for m in MATRIX_ORDER]

    b1 = ax.bar(x - w, s_mpi, w, label="MPI+OpenMP (melhor config)", color=COLORS["mpi_omp"])
    b2 = ax.bar(x, s_omp, w, label="OpenMP GPU (A100)", color=COLORS["omp_gpu"])
    b3 = ax.bar(x + w, s_cud, w, label="CUDA Nativo (A100)", color=COLORS["cuda"])

    ax.axhline(1.0, color=COLORS["seq"], linestyle="--", linewidth=1.2, label="Baseline Sequencial (1,0x)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([MATRIX_LABELS[m] for m in MATRIX_ORDER])
    ax.set_ylabel("Speedup (T_seq / T_par) — escala log")
    ax.set_title("Speedup em Relação ao Baseline Sequencial")
    ax.set_ylim(0.15, max(s_cud) * 3.0)
    ax.legend(loc="upper left")

    for bars in (b1, b2, b3):
        annotate_bars(ax, bars, fmt="{:.2f}x", fontsize=8.5, y_offset=3)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "02_speedup_paradigmas.png"))
    plt.close(fig)

def plot_escalabilidade_forte(seq, mpi_rows):
    cfg_order = ["1x1", "1x4", "1x8", "2x4", "4x4", "4x8"]
    cfg_cores = {"1x1": 1, "1x4": 4, "1x8": 8, "2x4": 8, "4x4": 16, "4x8": 32}

    by_mat_cfg = {(r["matriz_key"], r["cfg"]): r for r in mpi_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    mat_colors = {
        "add20": "#2A9D8F",
        "bcsstk21": "#2E86AB",
        "memplus": "#F18F01",
        "thermal2": "#C1121F",
    }
    markers = {"add20": "o", "bcsstk21": "s", "memplus": "^", "thermal2": "D"}
    label_offsets_spd = {"add20": (0, -13), "bcsstk21": (0, 7), "memplus": (0, 7), "thermal2": (0, -14)}
    label_offsets_eff = {"add20": (0, -13), "bcsstk21": (0, 7), "memplus": (0, 7), "thermal2": (0, -14)}

    x_idx = np.arange(len(cfg_order))
    ideal_speedup = [cfg_cores[c] for c in cfg_order]

    ax1.plot(x_idx, ideal_speedup, linestyle="--", color=COLORS["ideal"], linewidth=1.5, label="Speedup Ideal (S = P)")
    ax2.axhline(100.0, linestyle="--", color=COLORS["ideal"], linewidth=1.5, label="Eficiência Ideal (100%)")

    for m in MATRIX_ORDER:
        xs, spds, effs = [], [], []
        base_row = by_mat_cfg.get((m, "1x1"))
        t_base = base_row["tempo_solver_s"] if base_row is not None else seq[m]["tempo_solver_s"]

        for idx, cfg in enumerate(cfg_order):
            row = by_mat_cfg.get((m, cfg))
            if row is None:
                continue
            s = t_base / row["tempo_solver_s"]
            e = (s / cfg_cores[cfg]) * 100.0
            xs.append(idx)
            spds.append(s)
            effs.append(e)

        lbl = MATRIX_SHORT[m]
        ax1.plot(xs, spds, marker=markers[m], linewidth=2.2, color=mat_colors[m], label=lbl)
        ax2.plot(xs, effs, marker=markers[m], linewidth=2.2, color=mat_colors[m], label=lbl)

        for xi, si, ei in zip(xs, spds, effs):
            if xi in (0, 2, 3, 4, 5):
                ax1.annotate(f"{si:.2f}x", (xi, si), textcoords="offset points",
                             xytext=label_offsets_spd[m], ha="center", fontsize=7.5, color=mat_colors[m])
                ax2.annotate(f"{ei:.1f}%", (xi, ei), textcoords="offset points",
                             xytext=label_offsets_eff[m], ha="center", fontsize=7.5, color=mat_colors[m])

    x_labels = [f"{c}\n({cfg_cores[c]}c)" for c in cfg_order]
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Speedup")
    ax1.set_title("Escalabilidade Forte (Baseline 1x1 | thermal2 vs. Seq)")
    ax1.set_ylim(-1.0, 35)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("Eficiência Paralela (%)")
    ax2.set_title("Eficiência Paralela (S / P × 100%)")
    ax2.set_ylim(-5, 118)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Análise de Escalabilidade Forte e Eficiência — MPI + OpenMP", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "03_escalabilidade_forte_mpi_omp.png"))
    plt.close(fig)

def plot_escalabilidade_fraca(seq, mpi_rows, omp_gpu, cuda):
    by_mat_cfg = {(r["matriz_key"], r["cfg"]): r for r in mpi_rows}
    pairs = [
        ("add20", "1x1", 1),
        ("bcsstk21", "1x4", 4),
        ("memplus", "4x4", 16),
        ("thermal2", "4x8", 32),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    labels = []
    mflops_vals = []
    us_per_nnz_core = []
    for m, cfg, cores in pairs:
        row = by_mat_cfg[(m, cfg)]
        labels.append(f"{m}\n{cfg} ({cores}c)\n{row['nnz']:,} NNZ".replace(",", "."))
        mflops_vals.append(row["mflops"])
        load_per_core = row["nnz"] / cores
        us_per_nnz_core.append((row["tempo_medio_iter_ms"] * 1000.0) / load_per_core)

    x = np.arange(len(pairs))
    bars = ax1.bar(x, mflops_vals, width=0.5, color=COLORS["mpi_omp"], label="Throughput Agregado (MFlops/s)")
    annotate_bars(ax1, bars, fmt="{:.0f}", fontsize=8.5, y_offset=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Throughput Agregado (MFlops/s)", color=COLORS["mpi_omp"])
    ax1.set_title("Escalabilidade Fraca: Aumento Conjunto de NNZ e Núcleos")
    ax1.set_ylim(0, max(mflops_vals) * 1.28)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, us_per_nnz_core, color=COLORS["comm"], marker="o", linewidth=2.2,
               label="Custo por (NNZ / núcleo) [µs]")
    ax1_r.set_ylabel("Tempo/Iteração por (NNZ / núcleo) [µs]", color=COLORS["comm"])
    ax1_r.set_ylim(0, max(us_per_nnz_core) * 1.28)
    for xi, yi in zip(x, us_per_nnz_core):
        ax1_r.annotate(f"{yi:.3f} µs", (xi, yi), textcoords="offset points",
                       xytext=(0, 9), ha="center", fontsize=8, fontweight="bold", color=COLORS["comm"])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    nnz_sorted = sorted(MATRIX_ORDER, key=lambda m: seq[m]["nnz"])
    nnzs = [seq[m]["nnz"] for m in nnz_sorted]
    mpi_32 = [by_mat_cfg[(m, "4x8")]["tempo_medio_iter_ms"] for m in nnz_sorted]
    it_seq = [seq[m]["tempo_medio_iter_ms"] for m in nnz_sorted]
    it_omp = [omp_gpu[m]["tempo_medio_iter_ms"] for m in nnz_sorted]
    it_cud = [cuda[m]["tempo_medio_iter_ms"] for m in nnz_sorted]

    ax2.plot(nnzs, it_seq, marker="o", linewidth=2.2, color=COLORS["seq"], label="Sequencial (1 core)")
    ax2.plot(nnzs, mpi_32, marker="s", linewidth=2.2, color=COLORS["mpi_omp"], label="MPI+OpenMP (4x8 = 32 cores)")
    ax2.plot(nnzs, it_omp, marker="^", linewidth=2.2, color=COLORS["omp_gpu"], label="OpenMP GPU (A100)")
    ax2.plot(nnzs, it_cud, marker="D", linewidth=2.2, color=COLORS["cuda"], label="CUDA Nativo (A100)")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Tamanho da Entrada (NNZ no CSR) — escala log")
    ax2.set_ylabel("Tempo Médio por Iteração (ms) — escala log")
    ax2.set_title("Sensibilidade do Tempo por Iteração ao Tamanho da Matriz")
    ax2.set_ylim(0.008, max(it_seq) * 2.2)
    ax2.legend(loc="upper left", fontsize=8.5)

    mat_ann_offsets = {"add20": (-6, -13), "bcsstk21": (12, 8), "memplus": (0, 8), "thermal2": (-12, 8)}
    mat_ann_y = {"add20": mpi_32[0], "bcsstk21": it_seq[1], "memplus": it_seq[2], "thermal2": it_seq[3]}
    for m, nx in zip(nnz_sorted, nnzs):
        ax2.annotate(m, (nx, mat_ann_y[m]), textcoords="offset points",
                     xytext=mat_ann_offsets[m], ha="center", fontsize=8, color="#333333")

    fig.suptitle("Escalabilidade Fraca e Comportamento com o Tamanho da Entrada", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "04_escalabilidade_fraca.png"))
    plt.close(fig)

def plot_overhead_comunicacao_mpi(mpi_rows):
    by_mat_cfg = {(r["matriz_key"], r["cfg"]): r for r in mpi_rows}
    cfg_order = ["1x1", "1x4", "1x8", "2x4", "4x4", "4x8"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    focus_items = [
        ("memplus\n1x1", "memplus", "1x1"),
        ("memplus\n1x4", "memplus", "1x4"),
        ("memplus\n2x4", "memplus", "2x4"),
        ("memplus\n4x4", "memplus", "4x4"),
        ("memplus\n4x8", "memplus", "4x8"),
        ("thermal2\n4x4 (÷20)", "thermal2", "4x4"),
        ("thermal2\n4x8 (÷20)", "thermal2", "4x8"),
    ]
    x = np.arange(len(focus_items))
    comp_vals = []
    comm_vals = []
    pcts = []
    for _, m, cfg in focus_items:
        row = by_mat_cfg[(m, cfg)]
        scale = 20.0 if m == "thermal2" else 1.0
        comm = row["tempo_comunicacao_s"] / scale
        comp = max(0.0, row["tempo_solver_s"] - row["tempo_comunicacao_s"]) / scale
        comp_vals.append(comp)
        comm_vals.append(comm)
        pcts.append((row["tempo_comunicacao_s"] / row["tempo_solver_s"]) * 100.0)

    ax1.bar(x, comp_vals, width=0.55, label="Computação Local (OpenMP)", color=COLORS["comp"])
    ax1.bar(x, comm_vals, width=0.55, bottom=comp_vals, label="Comunicação MPI (Allgatherv + Allreduce)", color=COLORS["comm"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in focus_items], fontsize=8.5)
    ax1.set_ylabel("Tempo do Solver (s) [thermal2 escalada ÷20]")
    ax1.set_title("Decomposição: Computação Local vs. Comunicação MPI")
    ax1.set_ylim(0, max(c + m for c, m in zip(comp_vals, comm_vals)) * 1.18)
    ax1.legend(loc="upper right", fontsize=8)

    for xi, c, cm, p in zip(x, comp_vals, comm_vals, pcts):
        ax1.annotate(f"{p:.1f}% comm", (xi, c + cm), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=8, fontweight="bold", color=COLORS["comm"])

    mat_colors = {"add20": "#2A9D8F", "bcsstk21": "#2E86AB", "memplus": "#F18F01", "thermal2": "#C1121F"}
    markers = {"add20": "o", "bcsstk21": "s", "memplus": "^", "thermal2": "D"}
    offsets_pct = {"bcsstk21": (0, 7), "add20": (0, 6), "memplus": (0, -13), "thermal2": (0, -14)}
    x_idx = np.arange(len(cfg_order))

    for m in MATRIX_ORDER:
        xs, ys = [], []
        for idx, cfg in enumerate(cfg_order):
            row = by_mat_cfg.get((m, cfg))
            if row is None:
                continue
            xs.append(idx)
            ys.append((row["tempo_comunicacao_s"] / row["tempo_solver_s"]) * 100.0)
        ax2.plot(xs, ys, marker=markers[m], linewidth=2.2, color=mat_colors[m], label=MATRIX_SHORT[m])
        for xi, yi in zip(xs, ys):
            if xi >= 3:
                ax2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points",
                             xytext=offsets_pct[m], ha="center", fontsize=7.5, color=mat_colors[m])

    ax2.annotate("~2% a 4% (sem rede inter-nó)", xy=(1, 3.5), xytext=(0.4, 18),
                 arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
                 fontsize=8, color="#444444")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(cfg_order)
    ax2.set_xlabel("Configuração (Processos MPI x Threads OpenMP)")
    ax2.set_ylabel("Fração do Tempo em Comunicação MPI (%)")
    ax2.set_title("Overhead Relativo de Comunicação vs. Matriz e Processos")
    ax2.set_ylim(0, 88)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Análise de Overhead de Comunicação no Modelo BSP (MPI + OpenMP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "05_overhead_comunicacao_mpi.png"))
    plt.close(fig)

def plot_gpu_comparacao_e_transferencia(omp_gpu, cuda):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(MATRIX_ORDER))
    w = 0.34

    t_omp = [omp_gpu[m]["tempo_solver_s"] for m in MATRIX_ORDER]
    t_cud = [cuda[m]["tempo_solver_s"] for m in MATRIX_ORDER]

    b1 = ax1.bar(x - w / 2, t_omp, w, label="OpenMP GPU (nvc -mp=gpu)", color=COLORS["omp_gpu"])
    b2 = ax1.bar(x + w / 2, t_cud, w, label="CUDA Nativo (nvcc)", color=COLORS["cuda"])
    annotate_bars(ax1, b1, fmt="{:.2f}s", fontsize=8, y_offset=2)
    annotate_bars(ax1, b2, fmt="{:.2f}s", fontsize=8, y_offset=2)

    for xi, to, tc in zip(x, t_omp, t_cud):
        gain = to / tc
        ax1.annotate(
            f"CUDA {gain:.2f}x",
            xy=(xi, max(to, tc)),
            xytext=(0, 16),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1B4332",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([MATRIX_LABELS[m] for m in MATRIX_ORDER], fontsize=9)
    ax1.set_ylabel("Tempo do Solver na GPU (s)")
    ax1.set_title("OpenMP Offloading vs. CUDA Nativo (NVIDIA A100)")
    ax1.set_ylim(0, max(t_omp) * 1.22)
    ax1.legend(loc="upper left")

    pct_omp = [(omp_gpu[m]["tempo_transferencia_s"] / (omp_gpu[m]["tempo_transferencia_s"] + omp_gpu[m]["tempo_solver_s"])) * 100.0 for m in MATRIX_ORDER]
    pct_cud = [(cuda[m]["tempo_transferencia_s"] / (cuda[m]["tempo_transferencia_s"] + cuda[m]["tempo_solver_s"])) * 100.0 for m in MATRIX_ORDER]

    c1 = ax2.bar(x - w / 2, pct_omp, w, label="OpenMP GPU (% Transferência H2D+D2H)", color="#F4A261")
    c2 = ax2.bar(x + w / 2, pct_cud, w, label="CUDA Nativo (% Transferência H2D+D2H)", color=COLORS["transfer"])

    for xi, m in enumerate(MATRIX_ORDER):
        ax2.annotate(
            f"{pct_omp[xi]:.2f}%\n({omp_gpu[m]['tempo_transferencia_s']:.2f}s)",
            xy=(c1[xi].get_x() + c1[xi].get_width() / 2, pct_omp[xi]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        ax2.annotate(
            f"{pct_cud[xi]:.2f}%\n({cuda[m]['tempo_transferencia_s']:.2f}s)",
            xy=(c2[xi].get_x() + c2[xi].get_width() / 2, pct_cud[xi]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([MATRIX_LABELS[m] for m in MATRIX_ORDER], fontsize=9)
    ax2.set_ylabel("Impacto da Transferência CPU <-> GPU (%)")
    ax2.set_title("Peso da Transferência PCIe no Tempo Total de GPU")
    ax2.set_ylim(0, max(max(pct_omp), max(pct_cud)) * 1.32)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Avaliação em GPU (NVIDIA A100): OpenMP Target vs. CUDA e Custo de Transferência", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "06_gpu_omp_vs_cuda_transferencia.png"))
    plt.close(fig)


def export_summary(seq, mpi_best, omp_gpu, cuda):
    summary_path = os.path.join(RESULTS_DIR, "resumo_comparativo.csv")
    fieldnames = [
        "matriz", "dimensao", "nnz", "iteracoes_cpu", "iteracoes_gpu",
        "seq_solver_s", "mpi_omp_cfg", "mpi_omp_solver_s", "mpi_omp_comm_s",
        "mpi_omp_comm_pct", "mpi_omp_speedup", "mpi_omp_eficiencia_pct",
        "omp_gpu_solver_s", "omp_gpu_transfer_s", "omp_gpu_speedup",
        "cuda_solver_s", "cuda_transfer_s", "cuda_speedup", "cuda_vs_omp_gpu"
    ]

    print("\n" + "=" * 105)
    print("RESUMO CONSOLIDADO DOS EXPERIMENTOS (NPAD)")
    print("=" * 105)
    print(f"{'Matriz':<10} {'Seq (s)':>10} {'MPI+OMP (s)':>16} {'OMP-GPU (s)':>13} {'CUDA (s)':>11} {'Spd MPI':>9} {'Spd GPU':>9} {'Spd CUDA':>10} {'CUDA/OMP':>9}")
    print("-" * 105)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in MATRIX_ORDER:
            s_row = seq[m]
            m_row = mpi_best[m]
            o_row = omp_gpu[m]
            c_row = cuda[m]

            spd_mpi = s_row["tempo_solver_s"] / m_row["tempo_solver_s"]
            eff_mpi = (spd_mpi / m_row["cores"]) * 100.0
            comm_pct = (m_row["tempo_comunicacao_s"] / m_row["tempo_solver_s"]) * 100.0
            spd_omp = s_row["tempo_solver_s"] / o_row["tempo_solver_s"]
            spd_cud = s_row["tempo_solver_s"] / c_row["tempo_solver_s"]
            cud_vs_omp = o_row["tempo_solver_s"] / c_row["tempo_solver_s"]

            print(
                f"{m:<10} {s_row['tempo_solver_s']:>10.2f} "
                f"{m_row['tempo_solver_s']:>8.2f} ({m_row['cfg']:>3}) "
                f"{o_row['tempo_solver_s']:>13.2f} {c_row['tempo_solver_s']:>11.2f} "
                f"{spd_mpi:>8.2f}x {spd_omp:>8.2f}x {spd_cud:>9.2f}x {cud_vs_omp:>8.2f}x"
            )

            writer.writerow({
                "matriz": m,
                "dimensao": s_row["dimensao"],
                "nnz": s_row["nnz"],
                "iteracoes_cpu": s_row["iteracoes"],
                "iteracoes_gpu": c_row["iteracoes"],
                "seq_solver_s": f"{s_row['tempo_solver_s']:.6f}",
                "mpi_omp_cfg": m_row["cfg"],
                "mpi_omp_solver_s": f"{m_row['tempo_solver_s']:.6f}",
                "mpi_omp_comm_s": f"{m_row['tempo_comunicacao_s']:.6f}",
                "mpi_omp_comm_pct": f"{comm_pct:.2f}",
                "mpi_omp_speedup": f"{spd_mpi:.4f}",
                "mpi_omp_eficiencia_pct": f"{eff_mpi:.2f}",
                "omp_gpu_solver_s": f"{o_row['tempo_solver_s']:.6f}",
                "omp_gpu_transfer_s": f"{o_row['tempo_transferencia_s']:.6f}",
                "omp_gpu_speedup": f"{spd_omp:.4f}",
                "cuda_solver_s": f"{c_row['tempo_solver_s']:.6f}",
                "cuda_transfer_s": f"{c_row['tempo_transferencia_s']:.6f}",
                "cuda_speedup": f"{spd_cud:.4f}",
                "cuda_vs_omp_gpu": f"{cud_vs_omp:.4f}",
            })
    print("=" * 105)
    print(f"Tabela salva em: {summary_path}")

def main():
    setup_style()
    os.makedirs(PLOTS_DIR, exist_ok=True)

    seq_rows = load_csv_rows("results_seq.csv")
    mpi_rows = load_csv_rows("results_mpi_omp.csv")
    omp_rows = load_csv_rows("results_omp_gpu.csv")
    cuda_rows = load_csv_rows("results_cuda.csv")

    target_iters = {"thermal2": 155000}
    seq = latest_by_matrix(seq_rows, target_iters=target_iters)
    mpi_best = best_mpi_by_matrix(mpi_rows, target_iters=target_iters)
    omp_gpu = latest_by_matrix(omp_rows, target_iters=target_iters)
    cuda = latest_by_matrix(cuda_rows, target_iters=target_iters)

    plot_tempo_e_throughput(seq, mpi_best, omp_gpu, cuda)
    plot_speedup_global(seq, mpi_best, omp_gpu, cuda)
    plot_escalabilidade_forte(seq, mpi_rows)
    plot_escalabilidade_fraca(seq, mpi_rows, omp_gpu, cuda)
    plot_overhead_comunicacao_mpi(mpi_rows)
    plot_gpu_comparacao_e_transferencia(omp_gpu, cuda)
    export_summary(seq, mpi_best, omp_gpu, cuda)

    print(f"Gráficos gerados com sucesso em: {PLOTS_DIR}/")

if __name__ == "__main__":
    main()