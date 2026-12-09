#!/usr/bin/env python3
import argparse
import re
from collections import defaultdict
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def parse_gtsam_dot(dot_path: str):
    """
    Parses a GTSAM NonlinearFactorGraph .dot file into a bipartite graph
    of variable nodes (x0, v0, b0...) and factor nodes (factor0, factor1...).
    """
    text = Path(dot_path).read_text()

    variables = {}  # node_id -> label (e.g., "x0")
    factors = {}    # node_id -> label (e.g., "factor12")
    edges = []      # (u, v)

    node_pattern = re.compile(r'^\s*([A-Za-z0-9_]+)\s*\[([^\]]*)\]\s*;?', re.MULTILINE)
    label_pattern = re.compile(r'label\s*=\s*"([^"]*)"')
    edge_pattern = re.compile(r'^\s*([A-Za-z0-9_]+)\s*--?\s*([A-Za-z0-9_]+)', re.MULTILINE)

    for match in node_pattern.finditer(text):
        node_id, attrs = match.group(1), match.group(2)
        if node_id in ("graph", "node", "edge"):
            continue
        lbl_match = label_pattern.search(attrs)
        label = lbl_match.group(1) if lbl_match else node_id

        if node_id.startswith("factor") or "shape=point" in attrs or "shape=box" in attrs:
            factors[node_id] = label if label else node_id
        else:
            variables[node_id] = label if label else node_id

    for match in edge_pattern.finditer(text):
        u, v = match.group(1), match.group(2)
        edges.append((u, v))
        for n in (u, v):
            if n not in variables and n not in factors:
                if n.startswith("factor"):
                    factors[n] = n
                else:
                    variables[n] = n

    G = nx.Graph()
    for vid, lbl in variables.items():
        G.add_node(vid, kind="variable", label=lbl)
    for fid, lbl in factors.items():
        G.add_node(fid, kind="factor", label=lbl)
    for u, v in edges:
        G.add_edge(u, v)

    return G, variables, factors


def split_symbol(label: str):
    """Splits 'x12' -> ('x', 12). Returns (label, None) if non-standard."""
    m = re.match(r'^([a-zA-Z]+)(\d+)$', label)
    if m:
        return m.group(1).lower(), int(m.group(2))
    return label, None


def analyze_graph(G: nx.Graph, variables: dict, factors: dict):
    issues = defaultdict(list)
    var_by_type_idx = {}
    unary_factors = defaultdict(list)

    for fid in factors:
        nbrs = list(G.neighbors(fid))
        if len(nbrs) == 1:
            unary_factors[nbrs[0]].append(fid)

    # 1. Inspect every variable node
    for vid, lbl in variables.items():
        deg = G.degree(vid)
        prefix, idx = split_symbol(lbl)
        if idx is not None:
            var_by_type_idx[(prefix, idx)] = vid

        if deg == 0:
            issues["ORPHAN_VARIABLES (degree=0, guaranteed singular)"].append(
                f"{lbl} ({vid}) has NO attached factors!"
            )

    # 2. Check initial priors on minimum index present
    indices_by_type = defaultdict(list)
    for (prefix, idx) in var_by_type_idx:
        indices_by_type[prefix].append(idx)

    for prefix in ("x", "v", "b"):
        if indices_by_type[prefix]:
            min_idx = min(indices_by_type[prefix])
            vid = var_by_type_idx[(prefix, min_idx)]
            if len(unary_factors[vid]) == 0:
                issues["MISSING_INITIAL_PRIOR"].append(
                    f"Earliest '{prefix}' state {prefix}{min_idx} has NO unary PriorFactor! "
                    f"(If older states were marginalized, global gauge/velocity/bias may float)"
                )

    # 3. Check 6-way IMU factor integrity across consecutive (x, v, b) states
    imu_factors = [fid for fid in factors if G.degree(fid) == 6]
    imu_covered_vars = set()
    for fid in imu_factors:
        imu_covered_vars.update(G.neighbors(fid))

    for (prefix, idx), vid in sorted(var_by_type_idx.items()):
        if prefix in ("v", "b") and vid not in imu_covered_vars:
            issues["UNCONSTRAINED_VEL_OR_BIAS (no 6-way CombinedImuFactor)"].append(
                f"{prefix}{idx} is not connected to any 6-variable IMU factor "
                f"(deg={G.degree(vid)}). Velocity/bias cannot be observed by Pose3/GPS alone!"
            )

    # 4. Check Pose3 (x_i) observability
    for (prefix, idx), vid in sorted(var_by_type_idx.items()):
        if prefix == "x":
            deg = G.degree(vid)
            if deg == 1 and len(unary_factors[vid]) == 1:
                issues["SINGLE_UNARY_POSE (underconstrained 6-DoF)"].append(
                    f"x{idx} only has 1 unary factor (e.g. 3-DoF GPSFactor without orientation/odom/IMU)."
                )

    # 5. Connected components check
    components = list(nx.connected_components(G))
    if len(components) > 1:
        for i, comp in enumerate(components):
            comp_vars = sorted([variables[n] for n in comp if n in variables])
            issues["DISCONNECTED_SUBGRAPHS"].append(
                f"Component {i+1} ({len(comp_vars)} vars): {comp_vars[:10]}"
                + (" ..." if len(comp_vars) > 10 else "")
            )

    # 6. Global anchor check
    x_unaries = [
        variables[vid]
        for (prefix, idx), vid in var_by_type_idx.items()
        if prefix == "x" and len(unary_factors[vid]) > 0
    ]
    if not x_unaries:
        issues["NO_GLOBAL_POSE_ANCHOR (Gauge Freedom)"].append(
            "NO Pose3 (x_i) has a unary factor (PriorFactor<Pose3> or GPSFactor). "
            "Relative factors alone leave global translation & yaw underdetermined!"
        )

    return issues, var_by_type_idx, unary_factors


def get_flagged_labels(issues: dict):
    flagged = set()
    for msg_list in issues.values():
        for msg in msg_list:
            flagged.update(re.findall(r'\b[xvb]\d+\b', msg))
    return flagged


def plot_matplotlib(G: nx.Graph, variables: dict, factors: dict, issues: dict, output_png: str, show: bool = True):
    """
    Plots the GTSAM factor graph with structured rows for X (Pose), V (Vel), and B (Bias)
    sorted by keyframe index along the X-axis so missing links stand out immediately.
    """
    flagged_labels = get_flagged_labels(issues)
    pos = {}

    row_y = {"x": 3.0, "v": 1.5, "b": 0.0}
    all_indices = sorted({
        split_symbol(lbl)[1]
        for lbl in variables.values()
        if split_symbol(lbl)[1] is not None
    })
    idx_to_x = {idx: float(col * 2.2) for col, idx in enumerate(all_indices)}

    # Position variable nodes in structured lanes (X top, V middle, B bottom)
    extra_col = len(all_indices) * 2.2
    for vid, lbl in variables.items():
        prefix, idx = split_symbol(lbl)
        if idx is not None and prefix in row_y:
            pos[vid] = (idx_to_x[idx], row_y[prefix])
        else:
            pos[vid] = (extra_col, -1.5)
            extra_col += 1.5

    # Position factor nodes near the centroid of their connected variables (with slight offsets)
    unary_count = defaultdict(int)
    for fid in factors:
        nbrs = [n for n in G.neighbors(fid) if n in pos]
        if len(nbrs) == 1:
            v = nbrs[0]
            vx, vy = pos[v]
            offset = 0.45 + 0.25 * unary_count[v]
            unary_count[v] += 1
            pos[fid] = (vx - 0.35, vy + offset)
        elif len(nbrs) > 1:
            cx = sum(pos[n][0] for n in nbrs) / len(nbrs)
            cy = sum(pos[n][1] for n in nbrs) / len(nbrs)
            # Nudge 6-way IMU factors slightly to the right so they don't overlap BetweenFactors
            if len(nbrs) == 6:
                cx += 0.2
            pos[fid] = (cx, cy)
        else:
            pos[fid] = (-1.5, -1.5)

    fig_width = max(11, min(26, len(all_indices) * 1.4 + 4))
    fig, ax = plt.subplots(figsize=(fig_width, 6.5), facecolor="#18181b")
    ax.set_facecolor("#18181b")

    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#71717a", width=1.2, alpha=0.75)

    # Categorize variable nodes
    normal_x, normal_v, normal_b, suspect_vars = [], [], [], []
    for vid, lbl in variables.items():
        prefix, _ = split_symbol(lbl)
        if lbl in flagged_labels or G.degree(vid) == 0:
            suspect_vars.append(vid)
        elif prefix == "x":
            normal_x.append(vid)
        elif prefix == "v":
            normal_v.append(vid)
        elif prefix == "b":
            normal_b.append(vid)
        else:
            normal_x.append(vid)

    nx.draw_networkx_nodes(G, pos, nodelist=normal_x, node_color="#38bdf8", node_size=520, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=normal_v, node_color="#4ade80", node_size=520, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=normal_b, node_color="#fbbf24", node_size=520, ax=ax)
    if suspect_vars:
        nx.draw_networkx_nodes(
            G, pos, nodelist=suspect_vars, node_color="#ef4444",
            edgecolors="#fef08a", linewidths=2.2, node_size=680, ax=ax
        )

    # Categorize factor nodes by degree (1=Prior/GPS, 2=Between, 6=CombinedIMU)
    f_unary = [f for f in factors if G.degree(f) == 1]
    f_binary = [f for f in factors if G.degree(f) == 2]
    f_imu = [f for f in factors if G.degree(f) == 6]
    f_other = [f for f in factors if G.degree(f) not in (1, 2, 6)]

    nx.draw_networkx_nodes(G, pos, nodelist=f_unary, node_color="#c084fc", node_shape="s", node_size=130, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=f_binary, node_color="#f4f4f5", node_shape="s", node_size=130, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=f_imu, node_color="#2dd4bf", node_shape="D", node_size=160, ax=ax)
    if f_other:
        nx.draw_networkx_nodes(G, pos, nodelist=f_other, node_color="#fb7185", node_shape="^", node_size=160, ax=ax)

    # Draw variable labels
    var_labels = {vid: lbl for vid, lbl in variables.items()}
    nx.draw_networkx_labels(G, pos, labels=var_labels, font_size=8.5, font_weight="bold", font_color="#09090b", ax=ax)

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="Pose3 (x)", markerfacecolor="#38bdf8", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="Velocity (v)", markerfacecolor="#4ade80", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="IMU Bias (b)", markerfacecolor="#fbbf24", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="Suspect / Underdetermined", markerfacecolor="#ef4444", markeredgecolor="#fef08a", markersize=11),
        Line2D([0], [0], marker="s", color="w", label="Unary Factor (Prior/GPS)", markerfacecolor="#c084fc", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Binary Factor (Between)", markerfacecolor="#f4f4f5", markersize=8),
        Line2D([0], [0], marker="D", color="w", label="6-Way CombinedIMU", markerfacecolor="#2dd4bf", markersize=8),
    ]
    ax.legend(handles=legend_elements, loc="upper right", facecolor="#27272a", edgecolor="#3f3f46", labelcolor="white", fontsize=8.5)

    status_title = "UNDERDETERMINED CANDIDATES HIGHLIGHTED IN RED" if issues else "TOPOLOGY CHECK PASSED"
    ax.set_title(f"GTSAM Factor Graph Diagnostic — {status_title}", color="white", fontsize=12, fontweight="bold", pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_png, dpi=180, facecolor=fig.get_facecolor())
    print(f"[OK] Matplotlib PNG saved to: {output_png}")

    if show:
        plt.show()


def visualize_pyvis(G: nx.Graph, variables: dict, factors: dict, issues: dict, output_html: str):
    from pyvis.network import Network

    flagged_labels = get_flagged_labels(issues)
    net = Network(height="850px", width="100%", bgcolor="#1e1e1e", font_color="white")
    net.barnes_hut(gravity=-4000, central_gravity=0.3, spring_length=110)

    color_map = {"x": "#4fc3f7", "v": "#81c784", "b": "#ffb74d"}

    for node, data in G.nodes(data=True):
        lbl = data["label"]
        if data["kind"] == "variable":
            prefix, _ = split_symbol(lbl)
            is_bad = lbl in flagged_labels or G.degree(node) == 0
            color = "#ff1744" if is_bad else color_map.get(prefix, "#ce93d8")
            size = 24 if is_bad else 16
            title = f"Variable: {lbl} | Degree: {G.degree(node)}" + (" [SUSPECT]" if is_bad else "")
            net.add_node(node, label=lbl, color=color, size=size, shape="dot", title=title)
        else:
            deg = G.degree(node)
            ftype = {1: "Prior/GPS (1-way)", 2: "Between (2-way)", 6: "CombinedIMU (6-way)"}.get(
                deg, f"Factor ({deg}-way)"
            )
            net.add_node(
                node,
                label="",
                color="#e0e0e0",
                size=7,
                shape="square",
                title=f"{lbl}: {ftype}",
            )

    for u, v in G.edges():
        net.add_edge(u, v, color="#616161")

    net.write_html(output_html)
    print(f"[OK] Interactive HTML graph saved to: {output_html}")


def main():
    parser = argparse.ArgumentParser(description="Analyze & visualize a GTSAM .dot factor graph")
    parser.add_argument(
        "dot_file",
        nargs="?",
        default="/tmp/open_vins_gps/debug_graph.dot",
        help="Path to GTSAM debug_graph.dot",
    )
    parser.add_argument("--png", default="/tmp/open_vins_gps/debug_graph.png", help="Output PNG path")
    parser.add_argument("--html", default="/tmp/open_vins_gps/debug_graph.html", help="Output HTML path")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening interactive window")
    args = parser.parse_args()

    G, variables, factors = parse_gtsam_dot(args.dot_file)
    issues, _, _ = analyze_graph(G, variables, factors)

    print("=" * 65)
    print(f"GTSAM GRAPH DIAGNOSTIC REPORT: {args.dot_file}")
    print(f"Total Variables: {len(variables)} | Total Factors: {len(factors)} | Edges: {G.number_of_edges()}")
    print("=" * 65)

    if not issues:
        print("[PASS] Topology looks structurally constrained! If GTSAM still threw")
        print("       IndeterminantLinearSystemException, inspect:")
        print("       1) Zero-dt IMU preintegration (deltaTij() == 0)")
        print("       2) Singular / zero-padded 6x6 odometry or 3x3 GPS covariance matrices")
        print("       3) NaN / Inf values in measurements or initial estimates")
    else:
        for category, msgs in issues.items():
            print(f"\n[!] {category} ({len(msgs)}):")
            for m in msgs:
                print(f"    - {m}")

    print("\n" + "=" * 65)
    visualize_pyvis(G, variables, factors, issues, args.html)
    plot_matplotlib(G, variables, factors, issues, args.png, show=not args.no_show)


if __name__ == "__main__":
    main()