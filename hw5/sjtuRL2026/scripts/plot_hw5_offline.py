"""Create the three Section 3 figures from the recorded formal experiments."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    results = root / "results" / "section3"
    manifest = json.loads((results / "manifest.json").read_text())
    figures = root / "template" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    logs, summary = {}, {}
    for name, run in manifest.items():
        assert run["status"] == "complete", name
        if run["kind"] != "offline":
            continue
        metrics = {}
        for line in (root / run["scalar_log"]).read_text().splitlines():
            record = json.loads(line)
            assert np.isfinite(record["value"]), (name, record)
            metrics.setdefault(record["name"], []).append((record["step"], record["value"]))
        logs[name] = {key: np.array(values) for key, values in metrics.items()}
        evaluations = logs[name]["eval_return"]
        expected_steps = 200000 if name in ("medium_iql", "hard_iql", "hard_awac", "hard_cql", "hard_dqn") else 100000
        assert evaluations[0, 0] == 0 and evaluations[-1, 0] == expected_steps
        summary[name] = {"final_step": int(evaluations[-1, 0]), "final_return": evaluations[-1, 1],
                         "final_episode_std": logs[name]["eval/return_std"][-1, 1],
                         "final_batch_q": logs[name]["q_values"][-1, 1],
                         "dataset_sha256": run["dataset_sha256"]}

    assert len(logs) == 16
    for metric in ("eval_return", "q_values"):
        np.testing.assert_array_equal(logs["medium_dqn"][metric], logs["medium_cql_alpha0"][metric])
    assert len({summary[f"hard_{m}"]["dataset_sha256"] for m in ("dqn", "cql", "awac", "iql")}) == 1
    assert summary["medium_cql_alpha0.1"]["dataset_sha256"] == summary["medium_cql_n10000"]["dataset_sha256"]

    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 11})

    def curve(ax, name, label, **kwargs):
        data = logs[name]["eval_return"]
        kwargs.setdefault("linewidth", 1.5)
        ax.plot(data[:, 0] / 1000, data[:, 1], label=label, **kwargs)

    def style(ax, title, ylabel="Evaluation return"):
        ax.set(title=title, xlabel="Offline updates (thousands)", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    figure = plt.figure(figsize=(11, 7.2), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)
    easy, medium, q_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :])
    curve(easy, "easy_dqn", "DQN")
    curve(easy, "easy_cql", "CQL, alpha=0.1")
    style(easy, "(a) Easy: DQN and CQL")
    for alpha in (0, 0.1, 1, 10):
        name = f"medium_cql_alpha{alpha}"
        curve(medium, name, f"CQL, alpha={alpha}")
        values = logs[name]["q_values"]
        values = values[values[:, 0] >= 100]
        blocks = np.ceil(values[:, 0] / 1000).astype(int)
        unique = np.unique(blocks)
        q_axis.plot(unique, [values[blocks == block, 1].mean() for block in unique], label=f"alpha={alpha}")
    curve(medium, "medium_dqn", "DQN (= alpha 0)", color="black", linestyle="--", linewidth=0.8)
    style(medium, "(b) Medium: CQL alpha sweep")
    style(q_axis, "(c) Medium: dataset-action Q-values", "Mean Q(s, dataset action)")
    figure.savefig(figures / "cql_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    curve(axes[0], "medium_iql", "IQL", color="tab:red")
    style(axes[0], "(a) Medium: IQL")
    for method in ("dqn", "cql", "awac", "iql"):
        curve(axes[1], f"hard_{method}", method.upper())
    style(axes[1], "(b) Hard: shared RND dataset")
    figure.savefig(figures / "policy_constraint_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    sizes = (1000, 5000, 10000, 20000)
    for size in sizes:
        curve(axes[0], f"medium_cql_n{size}", f"N={size:,}")
    style(axes[0], "(a) Medium: dataset-size ablation")
    means = [summary[f"medium_cql_n{size}"]["final_return"] for size in sizes]
    deviations = [summary[f"medium_cql_n{size}"]["final_episode_std"] for size in sizes]
    axes[1].errorbar(range(4), means, yerr=deviations, fmt="o", capsize=4, color="tab:blue")
    for index, mean in enumerate(means):
        axes[1].annotate(f"{mean:.1f}", (index, mean), xytext=(6, 7), textcoords="offset points")
    axes[1].set(xticks=range(4), xticklabels=[f"{size:,}" for size in sizes], xlabel="Dataset transitions",
                ylabel="Final evaluation return", title="(b) Final mean and episode SD")
    axes[1].grid(alpha=0.25)
    figure.savefig(figures / "dataset_size_ablation.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
