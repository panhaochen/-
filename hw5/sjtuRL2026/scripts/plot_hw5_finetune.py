"""Plot formal fine-tuning runs, including the offline-to-online boundary."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "results" / "section4"
    manifest = json.loads((output / "manifest.json").read_text())
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 10})
    figure, ax = plt.subplots(figsize=(9, 4.7), constrained_layout=True)
    statistics = {}
    for name, record in manifest.items():
        assert record["status"] == "complete", name
        summary = json.loads((root / record["summary"]).read_text())
        assert summary["offline_data_preserved"]
        assert summary["final_buffer_size"] == summary["initial_dataset_size"] + summary["online_steps"]
        evaluations = summary["evaluations"]
        steps = np.array([item["step"] for item in evaluations])
        returns = np.array([item["mean_return"] for item in evaluations])
        assert steps[0] == 0 and steps[-1] == summary["total_steps"]
        assert np.isfinite(returns).all()
        switch = summary["offline_steps"]
        assert any(item["step"] == switch and item["online_steps"] == 0 for item in evaluations)
        label = record.get("label", "CQL alpha=1, seed=1")
        ax.plot(steps / 1000, returns, "o-", linewidth=1.6, markersize=3.5, label=label)
        equal_budget = next((item["mean_return"] for item in evaluations if item["step"] == 200000), None)
        statistics[name] = {"offline_return": next(item["mean_return"] for item in evaluations if item["step"] == switch),
                            "final_return": float(returns[-1]), "last_five_returns": returns[-5:].tolist(),
                            "return_at_200000": equal_budget,
                            "last_five_mean": float(returns[-5:].mean()),
                            "last_five_min": float(returns[-5:].min()),
                            "last_five_max": float(returns[-5:].max()),
                            "all_last_five_at_least_minus40": bool(np.all(returns[-5:] >= -40)),
                            "online_steps": summary["online_steps"], "offline_steps": switch,
                            "final_buffer_size": summary["final_buffer_size"]}
    ax.axvline(switch / 1000, color="black", linestyle="--", linewidth=1.2, label="Online begins")
    ax.axhline(-40, color="tab:red", linestyle=":", linewidth=1.3, label="Assignment target: -40")
    ax.axvspan(0, switch / 1000, alpha=0.07, color="gray")
    ax.set(title="PointmassHard-v0: offline-to-online fine-tuning",
           xlabel="Training iterations (thousands)", ylabel="Mean evaluation return")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    directory = root / "template" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "online_finetuning.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    (output / "summary.json").write_text(json.dumps(statistics, indent=2) + "\n")
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
