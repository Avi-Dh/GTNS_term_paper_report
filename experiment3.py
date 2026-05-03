"""
The Limits of Influence: Hub Seeding & Weak Ties
End-to-end experiment script.

Usage:
    python experiment.py --facebook facebook_combined.txt \
                         --email email-Eu-core.txt \
                         --email_labels email-Eu-core-department-labels.txt

If dataset paths are omitted the script still runs all synthetic experiments.

Outputs (all written to ./results/):
    figures/              PNG plots for the report
    tables/               CSV tables for the report
    results_summary.txt   Human-readable summary for the Results section
"""

import argparse
import os
import random
import warnings
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import networkx as nx
from networkx.algorithms import community as nx_comm

warnings.filterwarnings("ignore")

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Output directories ────────────────────────────────────────────────────────
os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables",  exist_ok=True)

REPORT = []   # collects text lines for results_summary.txt


def log(msg=""):
    print(msg)
    REPORT.append(msg)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  GRAPH CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def make_er(n=200, p=0.012, seed=SEED):
    return nx.erdos_renyi_graph(n, p, seed=seed)

def make_ws(n=200, k=6, p=0.1, seed=SEED):
    return nx.watts_strogatz_graph(n, k, p, seed=seed)

def make_ba(n=200, m=3, seed=SEED):
    return nx.barabasi_albert_graph(n, m, seed=seed)

def make_sbm(sizes=None, p_in=0.15, p_out=0.003, seed=SEED):
    if sizes is None:
        sizes = [40] * 5   # 5 communities x 40 nodes = 200 total
    rng = np.random.default_rng(seed)
    probs = [[p_in if i == j else p_out for j in range(len(sizes))]
             for i in range(len(sizes))]
    G = nx.stochastic_block_model(sizes, probs, seed=int(rng.integers(1e6)))
    return G

def load_facebook(path):
    G = nx.read_edgelist(path, nodetype=int)
    G = G.to_undirected()
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G

def load_email(path):
    G = nx.read_edgelist(path, nodetype=int, create_using=nx.DiGraph())
    G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G

def load_email_labels(label_path, G):
    labels = {}
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                node, dept = int(parts[0]), int(parts[1])
                if node in G:
                    labels[node] = dept
    return labels


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  GRAPH STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def graph_stats(G, name):
    n      = G.number_of_nodes()
    m      = G.number_of_edges()
    d_vals = [d for _, d in G.degree()]
    d_mean = np.mean(d_vals)
    d_max  = max(d_vals)
    C      = nx.average_clustering(G)
    parts  = list(nx_comm.louvain_communities(G, seed=SEED))
    Q      = nx_comm.modularity(G, parts)
    log(f"  {name}: n={n}, m={m}, mean_deg={d_mean:.2f}, max_deg={d_max}, "
        f"clustering={C:.4f}, modularity_Q={Q:.4f}, communities={len(parts)}")
    return dict(name=name, n=n, m=m, mean_deg=round(d_mean, 2),
                max_deg=d_max, clustering=round(C, 4), modularity=round(Q, 4))


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  CASCADE SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_cascade(G, seed_nodes, q):
    """Synchronous threshold cascade. Returns (adoption_fraction, state_dict)."""
    state = {v: 0 for v in G.nodes()}
    for v in seed_nodes:
        state[v] = 1
    changed = True
    while changed:
        changed  = False
        new_state = state.copy()
        for v in G.nodes():
            if state[v] == 0:
                nbrs = list(G.neighbors(v))
                if not nbrs:
                    continue
                frac = sum(state[u] for u in nbrs) / len(nbrs)
                if frac >= q:
                    new_state[v] = 1
                    changed = True
        state = new_state
    adoption = sum(state.values()) / len(G)
    return adoption, state


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  SEEDING STRATEGIES
# ═══════════════════════════════════════════════════════════════════════════════

def seeds_random(G, k, rng=None):
    nodes = list(G.nodes())
    if rng is not None:
        return rng.choice(nodes, size=k, replace=False).tolist()
    return random.sample(nodes, k)

def seeds_degree(G, k):
    return [v for v, _ in sorted(G.degree(), key=lambda x: -x[1])[:k]]

def seeds_betweenness(G, k):
    bc = nx.betweenness_centrality(G)
    return sorted(bc, key=bc.__getitem__, reverse=True)[:k]

def seeds_community(G, k):
    """KL bisection -> densest sub-community by edge density -> top-k intra-degree nodes."""
    try:
        parts = list(nx_comm.kernighan_lin_bisection(G, seed=SEED))
    except Exception:
        parts = list(nx_comm.greedy_modularity_communities(G))
    best, best_density = None, -1
    for p in parts:
        sub = G.subgraph(p)
        np_ = len(p)
        ne  = sub.number_of_edges()
        density = (2 * ne / (np_ * (np_ - 1))) if np_ > 1 else 0
        if density > best_density:
            best, best_density = p, density
    sub    = G.subgraph(best)
    ranked = sorted(best, key=lambda v: sub.degree(v), reverse=True)
    return ranked[:k]

STRATEGIES = {
    "Random":      seeds_random,
    "Degree":      seeds_degree,
    "Betweenness": seeds_betweenness,
    "Community":   seeds_community,
}


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  RESIDUAL CLUSTER DENSITY  (Cluster Theorem check)
# ═══════════════════════════════════════════════════════════════════════════════

def residual_cluster_density(G, state, q):
    """
    For each B-node compute the fraction of its G-neighbours also in B.
    Returns:
        satisfying  – fraction of B-nodes with internal ratio > (1-q)
        max_frac    – maximum single-node internal fraction
    """
    b_nodes = {v for v, s in state.items() if s == 0}
    if len(b_nodes) < 2:
        return 0.0, 0.0

    fractions = []
    for v in b_nodes:
        nbrs = list(G.neighbors(v))
        if not nbrs:
            continue
        internal = sum(1 for u in nbrs if u in b_nodes)
        fractions.append(internal / len(nbrs))

    if not fractions:
        return 0.0, 0.0

    threshold  = 1 - q
    satisfying = sum(1 for f in fractions if f > threshold) / len(fractions)
    return satisfying, max(fractions)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Experiment 1 & 2  ────────────────────────────────────────────────────────

def exp_seeding(graphs_dict, q_vals, k, n_trials=50, label="Exp"):
    results = defaultdict(lambda: defaultdict(dict))
    for gname, G in graphs_dict.items():
        log(f"\n  [{label}] Graph: {gname}")
        for q in q_vals:
            for sname, sfunc in STRATEGIES.items():
                adoptions = []
                for t in range(n_trials):
                    rng = np.random.default_rng(SEED + t)
                    seeds = seeds_random(G, k, rng=rng) if sname == "Random" else sfunc(G, k)
                    frac, _ = run_cascade(G, seeds, q)
                    adoptions.append(frac)
                mean_a = float(np.mean(adoptions))
                results[gname][q][sname] = mean_a
                log(f"    q={q:.2f}, strategy={sname:12s}: mean adoption={mean_a:.4f}")
    return results


def plot_seeding_lines(results, label, q_vals, figname):
    """
    Line plot: x = q, y = mean adoption fraction, one line per strategy.
    One subplot per graph. More informative than bar charts when q coverage is dense.
    """
    graph_names = list(results.keys())
    strategies  = list(STRATEGIES.keys())
    colors      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    markers     = ["o", "s", "^", "D"]
    n_graphs    = len(graph_names)

    ncols = min(n_graphs, 2)
    nrows = (n_graphs + 1) // 2
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6.5 * ncols, 4.5 * nrows),
                             sharey=True, squeeze=False)
    axes_flat = [ax for row in axes for ax in row]

    for ax, gname in zip(axes_flat, graph_names):
        for sname, color, marker in zip(strategies, colors, markers):
            ys = [results[gname][q][sname] for q in q_vals]
            ax.plot(q_vals, ys, marker=marker, color=color,
                    label=sname, linewidth=2, markersize=6)
        ax.set_title(gname, fontsize=12, fontweight="bold")
        ax.set_xlabel("Threshold q")
        ax.set_xticks(q_vals)
        ax.set_xticklabels([f"{q:.2f}" for q in q_vals], rotation=45, ha="right")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    for ax in axes_flat[len(graph_names):]:
        ax.set_visible(False)

    axes_flat[0].set_ylabel("Mean Final Adoption")
    fig.suptitle(f"{label}: Seeding Strategy vs Threshold q", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"results/figures/{figname}.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved figure: results/figures/{figname}.png")


def plot_strategy_heatmap(results, q_vals, label, figname):
    """Heatmap: x = strategies, y = (graph, q), value = adoption."""
    graph_names = list(results.keys())
    strat_names = list(STRATEGIES.keys())

    row_labels = [f"{g}  q={q:.2f}" for g in graph_names for q in q_vals]
    data = np.array([
        [results[g][q][s] for s in strat_names]
        for g in graph_names
        for q in q_vals
    ])

    fig_h = max(4, 0.45 * len(row_labels) + 1.5)
    fig, ax = plt.subplots(figsize=(8, fig_h))
    im = ax.imshow(data, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(strat_names)))
    ax.set_xticklabels(strat_names, fontsize=10)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    for i in range(len(row_labels)):
        for j in range(len(strat_names)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="black", fontsize=7)
    plt.colorbar(im, ax=ax, label="Adoption fraction")
    ax.set_title(f"{label}: Adoption Heatmap (all q)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"results/figures/{figname}.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved figure: results/figures/{figname}.png")


def save_seeding_csv(results, q_vals, filename):
    import csv
    rows = []
    for gname, gdata in results.items():
        for q in q_vals:
            for sname, val in gdata[q].items():
                rows.append({"graph": gname, "q": q, "strategy": sname,
                             "mean_adoption": round(val, 4)})
    with open(f"results/tables/{filename}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["graph", "q", "strategy", "mean_adoption"])
        writer.writeheader()
        writer.writerows(rows)
    log(f"  Saved table: results/tables/{filename}.csv")


# ─── Experiment 3  ────────────────────────────────────────────────────────────

def exp_bridge_transition(q_vals, p_out_range, n_trials=50, sizes=None):
    if sizes is None:
        sizes = [40] * 5
    results = defaultdict(list)

    log("\n  [Exp3] SBM Bridge Phase Transition")
    for q in q_vals:
        log(f"    q = {q:.2f}")
        for p_out in p_out_range:
            crossings = 0
            for t in range(n_trials):
                G = make_sbm(sizes=sizes, p_in=0.15, p_out=p_out, seed=SEED + t)
                seed_nodes = [v for v, d in G.nodes(data=True) if d.get("block", 0) == 0]
                if not seed_nodes:
                    seed_nodes = list(G.nodes())[:sizes[0]]
                frac, state = run_cascade(G, seed_nodes, q)
                non_seed = [v for v in G.nodes() if v not in seed_nodes]
                if any(state[v] == 1 for v in non_seed):
                    crossings += 1
            results[q].append((p_out, crossings / n_trials))
    return results


def plot_bridge_transition(results, q_vals, formula_params=None, figname="exp3_bridge"):
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap   = plt.cm.plasma
    colors = [cmap(i / max(len(q_vals) - 1, 1)) for i in range(len(q_vals))]

    for q, color in zip(q_vals, colors):
        pts = results[q]
        xs  = [p for p, _ in pts]
        ys  = [c for _, c in pts]
        ax.plot(xs, ys, "o-", color=color, label=f"q = {q:.2f}",
                linewidth=2, markersize=4)
        if formula_params:
            d_bar, n_c = formula_params
            p_star = q * d_bar / n_c
            ax.axvline(p_star, color=color, linestyle="--", alpha=0.55,
                       label=f"$p^*$ (q={q:.2f}) = {p_star:.4f}")

    ax.set_xlabel("Inter-community edge probability $p_{out}$")
    ax.set_ylabel("Cascade crossing probability")
    ax.set_title("Exp 3: Bridge Phase Transition (SBM)", fontweight="bold")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/figures/{figname}.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved figure: results/figures/{figname}.png")


# ─── Experiment 4  ────────────────────────────────────────────────────────────

def exp_email_crossing(G, labels, q_vals, figname="exp4_email"):
    dept_to_nodes = defaultdict(list)
    for node, dept in labels.items():
        dept_to_nodes[dept].append(node)

    depts   = sorted(dept_to_nodes.keys())
    results = {}

    log("\n  [Exp4] Email EU Core Department Crossing")
    for q in q_vals:
        crossing_fracs = []
        for d in depts:
            seed_nodes = dept_to_nodes[d]
            if len(seed_nodes) < 2:
                continue
            frac, state = run_cascade(G, seed_nodes, q)
            non_seed    = [v for v in G.nodes() if v not in seed_nodes]
            crossed     = sum(state[v] for v in non_seed) / len(non_seed) if non_seed else 0.0
            crossing_fracs.append(crossed)
        results[q] = crossing_fracs
        log(f"    q={q:.2f}: mean cross-dept adoption = {np.mean(crossing_fracs):.4f}")

    # line plot: x = q, y = mean/median crossing fraction
    means   = [np.mean(results[q]) for q in q_vals]
    medians = [np.median(results[q]) for q in q_vals]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # left: per-department curves sorted by crossing at lowest q
    ax = axes[0]
    cmap   = plt.cm.viridis
    colors = [cmap(i / max(len(q_vals) - 1, 1)) for i in range(len(q_vals))]
    for q, color in zip(q_vals, colors):
        vals = sorted(results[q], reverse=True)
        ax.plot(range(len(vals)), vals, "-", color=color,
                label=f"q={q:.2f}", linewidth=1.8)
    ax.set_xlabel("Source department (sorted by crossing fraction)")
    ax.set_ylabel("Fraction of non-seed nodes adopting")
    ax.set_title("Per-department crossing (sorted)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # right: mean & median crossing vs q
    ax2 = axes[1]
    ax2.plot(q_vals, means,   "o-", color="#4C72B0", linewidth=2,
             markersize=7, label="Mean")
    ax2.plot(q_vals, medians, "s--", color="#DD8452", linewidth=2,
             markersize=7, label="Median")
    ax2.set_xlabel("Threshold q")
    ax2.set_ylabel("Cross-department adoption fraction")
    ax2.set_title("Aggregate crossing vs q", fontweight="bold")
    ax2.set_xticks(q_vals)
    ax2.set_xticklabels([f"{q:.2f}" for q in q_vals], rotation=45, ha="right")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    fig.suptitle("Exp 4: Email EU Core — Department-level Cascade Crossing",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"results/figures/{figname}.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"  Saved figure: results/figures/{figname}.png")
    return results


# ─── Experiment 5  ────────────────────────────────────────────────────────────

def exp_cluster_theorem(graphs_dict, q_vals, k, n_trials=20, label="Exp5"):
    """Run Cluster Theorem verification across multiple q values."""
    log(f"\n  [{label}] Cluster Theorem Verification across q = {q_vals}")

    all_results = {}   # q -> (all_satisfying, violation_count, total_failures)

    for q in q_vals:
        all_satisfying  = []
        violation_count = 0
        total_failures  = 0

        for gname, G in graphs_dict.items():
            for sname, sfunc in STRATEGIES.items():
                for t in range(n_trials):
                    rng = np.random.default_rng(SEED + t + 1000)
                    seeds = seeds_random(G, k, rng=rng) if sname == "Random" else sfunc(G, k)
                    frac, state = run_cascade(G, seeds, q)
                    if frac < 1.0:
                        total_failures += 1
                        sat_frac, max_f = residual_cluster_density(G, state, q)
                        all_satisfying.append(sat_frac)
                        if max_f <= (1 - q):
                            violation_count += 1

        all_results[q] = (all_satisfying, violation_count, total_failures)
        if total_failures > 0:
            pct = 100 * (total_failures - violation_count) / total_failures
            log(f"    q={q:.2f}: {total_failures} failures, theorem holds in "
                f"{total_failures - violation_count} ({pct:.1f}%), "
                f"mean B-node ratio = {np.mean(all_satisfying):.4f}")
        else:
            log(f"    q={q:.2f}: no cascade failures (all complete cascades)")

    # summary plot: for each q show histogram of satisfying fractions
    n_q = len(q_vals)
    ncols = min(n_q, 3)
    nrows = (n_q + 2) // 3
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4 * nrows),
                             sharey=False, squeeze=False)
    axes_flat = [ax for row in axes for ax in row]

    for ax, q in zip(axes_flat, q_vals):
        all_satisfying, violation_count, total_failures = all_results[q]
        if all_satisfying:
            ax.hist(all_satisfying, bins=20, color="#4C72B0",
                    edgecolor="white", alpha=0.85)
            ax.axvline(0.5, color="red", linestyle="--", linewidth=2)
            pct = 100 * (total_failures - violation_count) / total_failures if total_failures else 0
            ax.set_title(f"q={q:.2f}  (theorem: {pct:.0f}%)", fontsize=10)
        else:
            ax.text(0.5, 0.5, "No failures", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11)
            ax.set_title(f"q={q:.2f}", fontsize=10)
        ax.set_xlabel(f"Fraction B-nodes with ratio > {1-q:.2f}")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.3)

    for ax in axes_flat[n_q:]:
        ax.set_visible(False)

    fig.suptitle("Exp 5: Cluster Theorem Verification", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/figures/exp5_cluster_theorem.png", dpi=150, bbox_inches="tight")
    plt.close()
    log("  Saved figure: results/figures/exp5_cluster_theorem.png")

    # second panel: hold rate vs q (bar chart)
    q_with_failures = [q for q in q_vals
                       if all_results[q][2] > 0]
    hold_rates = [100 * (all_results[q][2] - all_results[q][1]) / all_results[q][2]
                  for q in q_with_failures]

    if q_with_failures:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.bar([f"{q:.2f}" for q in q_with_failures], hold_rates,
                color="#55A868", edgecolor="white", alpha=0.85)
        ax2.axhline(80, color="red", linestyle="--", linewidth=1.5,
                    label="80% reference line")
        ax2.set_xlabel("Threshold q")
        ax2.set_ylabel("Theorem hold rate (%)")
        ax2.set_title("Cluster Theorem hold rate across q values", fontweight="bold")
        ax2.set_ylim(0, 105)
        ax2.legend(fontsize=9)
        ax2.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/figures/exp5_hold_rate.png", dpi=150, bbox_inches="tight")
        plt.close()
        log("  Saved figure: results/figures/exp5_hold_rate.png")

    return all_results


# ─── Experiment 6  ────────────────────────────────────────────────────────────

def exp_seed_efficiency(graphs_dict, q_vals, seed_fracs, n_trials=30, label="Exp6"):
    """Vary seed fraction; record P(complete cascade) for each strategy and q."""
    log(f"\n  [{label}] Seed Efficiency across q = {q_vals}")

    # results[gname][q][sname] = list of (frac_k, p_complete)
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for gname, G in graphs_dict.items():
        n = G.number_of_nodes()
        for q in q_vals:
            for frac_k in seed_fracs:
                k = max(1, int(frac_k * n))
                for sname, sfunc in STRATEGIES.items():
                    completions = 0
                    for t in range(n_trials):
                        rng = np.random.default_rng(SEED + t + 2000)
                        seeds = seeds_random(G, k, rng=rng) if sname == "Random" else sfunc(G, k)
                        frac, _ = run_cascade(G, seeds, q)
                        if frac >= 0.999:
                            completions += 1
                    results[gname][q][sname].append((frac_k, completions / n_trials))

    colors  = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    markers = ["o", "s", "^", "D"]

    for gname in results:
        ncols = min(len(q_vals), 3)
        nrows = (len(q_vals) + 2) // 3
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5.5 * ncols, 4 * nrows),
                                 sharey=True, squeeze=False)
        axes_flat = [ax for row in axes for ax in row]

        for ax, q in zip(axes_flat, q_vals):
            for sname, color, marker in zip(STRATEGIES, colors, markers):
                pts = results[gname][q][sname]
                xs  = [p for p, _ in pts]
                ys  = [c for _, c in pts]
                ax.plot(xs, ys, marker=marker, color=color, label=sname,
                        linewidth=2, markersize=5)
            ax.set_title(f"q = {q:.2f}", fontsize=10)
            ax.set_xlabel("Seed fraction (k/n)")
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.set_ylabel("P(complete cascade)")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)

        for ax in axes_flat[len(q_vals):]:
            ax.set_visible(False)

        fig.suptitle(f"Exp 6: Seed Efficiency — {gname}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        figfile = f"results/figures/exp6_efficiency_{gname.replace(' ', '_')}.png"
        plt.savefig(figfile, dpi=150, bbox_inches="tight")
        plt.close()
        log(f"  Saved figure: {figfile}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  BRIDGE THEORY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def print_bridge_table(res3, q_vals, d_bar=6, n_c=100):
    import csv
    log("\n  Theoretical vs Empirical bridge threshold (d_bar=6, n_c=100):")
    log(f"  {'q':>5}  {'p*_theory':>12}  {'p*_empirical':>14}")
    rows = []
    for q in q_vals:
        p_star = q * d_bar / n_c
        pts    = res3[q]
        p_emp  = next((p for p, c in pts if c >= 0.5), None)
        p_emp_s = f"{p_emp:.4f}" if p_emp is not None else "N/A"
        log(f"  {q:>5.2f}  {p_star:>12.4f}  {p_emp_s:>14}")
        rows.append({"q": q, "p_star_theory": round(p_star, 5),
                     "p_star_empirical": p_emp_s})
    with open("results/tables/exp3_bridge_thresholds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["q", "p_star_theory", "p_star_empirical"])
        writer.writeheader()
        writer.writerows(rows)
    log("  Saved: results/tables/exp3_bridge_thresholds.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--facebook",     default=None)
    parser.add_argument("--email",        default=None)
    parser.add_argument("--email_labels", default=None)
    parser.add_argument("--fast",         action="store_true",
                        help="Reduce trial counts for quick testing")
    parser.add_argument("--sample",       type=int, default=1000,
                        help="Sample N nodes from Facebook (default: 1000)")
    args = parser.parse_args()

    n_trials_main = 5  if args.fast else 50
    n_trials_real = 5  if args.fast else 30
    n_trials_eff  = 5  if args.fast else 30
    n_trials_ct   = 5  if args.fast else 20

    log("=" * 70)
    log("  The Limits of Influence: Hub Seeding & Weak Ties")
    log("  Experiment Runner")
    log("=" * 70)

    # ── Build graphs ──────────────────────────────────────────────────────────
    log("\n[1] Building Synthetic Graphs  (n=200 each)")
    G_er  = make_er()
    G_ws  = make_ws()
    G_ba  = make_ba()
    G_sbm = make_sbm()

    synthetic_graphs = {
        "Erdos-Renyi":    G_er,
        "Watts-Strogatz": G_ws,
        "Barabasi-Albert":G_ba,
        "SBM":            G_sbm,
    }

    real_graphs = {}
    if args.facebook:
        log("\n[1b] Loading Facebook Ego Network")
        G_fb = load_facebook(args.facebook)
        if args.sample and args.sample < G_fb.number_of_nodes():
            rng_s         = np.random.default_rng(SEED)
            sampled_nodes = rng_s.choice(list(G_fb.nodes()), size=args.sample,
                                         replace=False).tolist()
            G_fb_sub      = G_fb.subgraph(sampled_nodes).copy()
            G_fb          = G_fb_sub.subgraph(
                max(nx.connected_components(G_fb_sub), key=len)).copy()
            log(f"  --sample: subgraph n={G_fb.number_of_nodes()}, "
                f"m={G_fb.number_of_edges()}")
        real_graphs["Facebook"] = G_fb

    G_email = None
    if args.email:
        log("\n[1c] Loading Email EU Core")
        G_email = load_email(args.email)
        real_graphs["Email-EU"] = G_email

    # ── Graph statistics ──────────────────────────────────────────────────────
    log("\n[2] Graph Statistics")
    import csv
    stat_rows = []
    for name, G in {**synthetic_graphs, **real_graphs}.items():
        stat_rows.append(graph_stats(G, name))
    with open("results/tables/graph_stats.csv", "w", newline="") as f:
        fields = ["name", "n", "m", "mean_deg", "max_deg", "clustering", "modularity"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stat_rows)
    log("  Saved: results/tables/graph_stats.csv")

    # ── Experiment 1: Synthetic graphs ────────────────────────────────────────
    #   Dense q coverage: 0.1 to 0.5 in steps of 0.05
    q_vals_synth = [round(q, 2) for q in np.arange(0.10, 0.55, 0.05)]
    log(f"\n[3] Experiment 1 — Synthetic Graphs  q = {q_vals_synth}")
    res1 = exp_seeding(synthetic_graphs, q_vals_synth, k=20,
                       n_trials=n_trials_main, label="Exp1")
    plot_seeding_lines(res1, "Exp 1", q_vals_synth, "exp1_synthetic_seeding")
    plot_strategy_heatmap(res1, q_vals_synth, "Exp 1 Synthetic", "exp1_heatmap")
    save_seeding_csv(res1, q_vals_synth, "exp1_synthetic")

    # ── Experiment 2: Facebook ────────────────────────────────────────────────
    #   Dense q coverage: 0.05 to 0.30 in steps of 0.05
    if "Facebook" in real_graphs:
        q_vals_fb = [round(q, 2) for q in np.arange(0.05, 0.35, 0.05)]
        log(f"\n[4] Experiment 2 — Facebook  q = {q_vals_fb}")
        res2 = exp_seeding({"Facebook": real_graphs["Facebook"]},
                           q_vals_fb, k=80,
                           n_trials=n_trials_real, label="Exp2")
        plot_seeding_lines(res2, "Exp 2 (Facebook)", q_vals_fb,
                           "exp2_facebook_seeding")
        plot_strategy_heatmap(res2, q_vals_fb, "Exp 2 Facebook", "exp2_heatmap")
        save_seeding_csv(res2, q_vals_fb, "exp2_facebook")
    else:
        log("\n[4] Skipped Experiment 2 (no Facebook data)")

    # ── Experiment 3: SBM bridge phase transition ─────────────────────────────
    #   q from 0.1 to 0.5 in steps of 0.1 — finer than before
    q_vals_bridge = [round(q, 2) for q in np.arange(0.10, 0.55, 0.10)]
    p_out_range   = np.linspace(0.0005, 0.02, 40)
    log(f"\n[5] Experiment 3 — Bridge Phase Transition  q = {q_vals_bridge}")
    res3 = exp_bridge_transition(q_vals_bridge, p_out_range,
                                 n_trials=n_trials_main)
    plot_bridge_transition(res3, q_vals_bridge, formula_params=(6, 100),
                           figname="exp3_bridge_transition")
    print_bridge_table(res3, q_vals_bridge)

    # save full crossing data
    with open("results/tables/exp3_bridge.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["q", "p_out", "crossing_prob"])
        writer.writeheader()
        for q in q_vals_bridge:
            for p_out, prob in res3[q]:
                writer.writerow({"q": q, "p_out": round(p_out, 6),
                                 "crossing_prob": round(prob, 4)})
    log("  Saved: results/tables/exp3_bridge.csv")

    # ── Experiment 4: Email EU Core ───────────────────────────────────────────
    #   q from 0.05 to 0.30 — low end added to show full transition
    if G_email is not None:
        q_vals_email = [round(q, 2) for q in np.arange(0.05, 0.35, 0.05)]
        log(f"\n[6] Experiment 4 — Email EU Core  q = {q_vals_email}")
        if args.email_labels:
            labels = load_email_labels(args.email_labels, G_email)
        else:
            log("    No label file — using Louvain communities as departments")
            louvain_parts = list(nx_comm.louvain_communities(G_email, seed=SEED))
            labels = {node: dept_id
                      for dept_id, part in enumerate(louvain_parts)
                      for node in part}
        res4 = exp_email_crossing(G_email, labels, q_vals_email)
    else:
        log("\n[6] Skipped Experiment 4 (no Email data)")

    # ── Experiment 5: Cluster Theorem ─────────────────────────────────────────
    #   Run across q = {0.2, 0.3, 0.4} so structural result is shown at 3 levels
    q_vals_ct = [0.20, 0.30, 0.40]
    log(f"\n[7] Experiment 5 — Cluster Theorem  q = {q_vals_ct}")
    all_graphs = {**synthetic_graphs, **real_graphs}
    ct_results = exp_cluster_theorem(all_graphs, q_vals_ct, k=20,
                                     n_trials=n_trials_ct)

    # ── Experiment 6: Seed efficiency ─────────────────────────────────────────
    #   q = {0.2, 0.3, 0.4} on WS and Facebook
    q_vals_eff = [0.20, 0.30, 0.40]
    seed_fracs = [0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
    log(f"\n[8] Experiment 6 — Seed Efficiency  q = {q_vals_eff}")
    eff_graphs = {"Watts-Strogatz": G_ws}
    if "Facebook" in real_graphs:
        eff_graphs["Facebook"] = real_graphs["Facebook"]
    res6 = exp_seed_efficiency(eff_graphs, q_vals_eff, seed_fracs,
                               n_trials=n_trials_eff)

    # ── Results summary ────────────────────────────────────────────────────────
    log("\n" + "=" * 70)
    log("  RESULTS SUMMARY")
    log("=" * 70)

    log("\n--- RQ1: Hub Seeding vs Community Seeding (crossover q) ---")
    for gname in list(synthetic_graphs.keys()):
        if gname not in res1:
            continue
        # find q where community first meets or beats degree
        crossover = None
        for q in q_vals_synth:
            deg_a = res1[gname][q].get("Degree", 0)
            com_a = res1[gname][q].get("Community", 0)
            if com_a >= deg_a and crossover is None:
                crossover = q
        log(f"  {gname}: Community >= Degree first at q = {crossover}")

    log("\n--- RQ2: Bridge Phase Transition ---")
    for q in q_vals_bridge:
        p_star = q * 6 / 100
        pts    = res3[q]
        p_emp  = next((p for p, c in pts if c >= 0.5), None)
        p_emp_s = f"{p_emp:.4f}" if p_emp is not None else "N/A"
        log(f"  q={q:.2f}: theory p*={p_star:.4f}, empirical 50%-crossing ~ {p_emp_s}")

    log("\n--- Cluster Theorem hold rates ---")
    for q in q_vals_ct:
        _, violations, total = ct_results[q]
        if total > 0:
            pct = 100 * (total - violations) / total
            log(f"  q={q:.2f}: {pct:.1f}% of {total} failures satisfy theorem")

    with open("results/results_summary.txt", "w") as f:
        f.write("\n".join(REPORT))
    print("\nAll done. Results in ./results/")


if __name__ == "__main__":
    main()