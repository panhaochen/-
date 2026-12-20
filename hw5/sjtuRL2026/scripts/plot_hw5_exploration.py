"""Plot the final Section 2 datasets and RND checkpoints without retraining."""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripting_utils import make_config
import sjtuRL2026.envs  # Register the Pointmass environments with Gym.
from sjtuRL2026.agents.rnd_agent import RNDAgent
from sjtuRL2026.infrastructure import pytorch_util as ptu


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / "template" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    ptu.init_gpu(use_gpu=False)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
    random_figure, random_axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    rnd_figure, rnd_axes = plt.subplots(2, 3, figsize=(12, 7.7), constrained_layout=True)
    checks = []

    for column, difficulty in enumerate(("easy", "medium", "hard")):
        config = make_config(str(root / "experiments" / "exploration" / f"pointmass_{difficulty}_rnd.yaml"))
        env = config["make_env"]()
        pointmass = env.unwrapped
        for method, ax in (("random", random_axes[column]), ("rnd", rnd_axes[0, column])):
            with (root / "datasets" / f"pointmass_{difficulty}_{method}.pkl").open("rb") as source:
                buffer = pickle.load(source)
            count = len(buffer)
            assert count == 10000
            observations = buffer.observations[:count]
            assert np.isfinite(observations).all()
            assert np.isfinite(buffer.next_observations[:count]).all()
            assert np.isfinite(buffer.rewards[:count]).all()
            assert np.all((0 <= buffer.actions[:count]) & (buffer.actions[:count] < 5))
            # The supplied random config imposes a 100-step TimeLimit. Its
            # truncations deliberately retain done=False for bootstrapping.
            horizon = min(pointmass.max_episode_steps, 100) if method == "random" else pointmass.max_episode_steps
            episode_steps = 0
            for index in range(count - 1):
                episode_steps += 1
                if buffer.dones[index] or episode_steps == horizon:
                    episode_steps = 0
                else:
                    assert np.allclose(buffer.next_observations[index], observations[index + 1])
            cells = np.floor(observations * np.array(pointmass.walls.shape)).astype(int)
            cells = np.minimum(cells, np.array(pointmass.walls.shape) - 1)
            assert np.all(pointmass.walls[cells[:, 0], cells[:, 1]] == 0)
            checks.append({"environment": difficulty, "method": method, "transitions": count,
                           "visited_cells": len(np.unique(cells, axis=0)),
                           "free_cells": int((pointmass.walls == 0).sum()),
                           "goal_transitions": int((buffer.rewards[:count] == 0).sum()),
                           "continuity_passed": True})
            pointmass.plot_walls(ax)
            ax.scatter(observations[:, 0], observations[:, 1], s=3, alpha=0.15)
            pointmass.plot_keypoints(ax)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="x", ylabel="y", title=f"{difficulty.title()} - {method.upper()}")
            ax.set_aspect("equal", adjustable="box")

        agent = RNDAgent((2,), env.action_space.n, **config["agent_kwargs"])
        checkpoint = torch.load(root / "exploration_visualization" / f"{config['log_name']}.pt", map_location="cpu")
        assert checkpoint["seed"] == 1 and checkpoint["total_steps"] == 10000
        agent.load_state_dict(checkpoint["agent_state_dict"])
        agent.eval()
        grid = torch.linspace(0, 1, 100)
        xx, yy = torch.meshgrid(grid, grid, indexing="ij")
        states = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        with torch.no_grad():
            errors = torch.norm(agent.rnd_net(states) - agent.rnd_target_net(states), dim=-1).reshape(100, 100)
        ax = rnd_axes[1, column]
        image = ax.imshow(errors.numpy().T, extent=(0, 1, 0, 1), origin="lower", cmap="hot")
        ax.set(xlabel="x", ylabel="y", title=f"{difficulty.title()} - RND error")
        colorbar = rnd_figure.colorbar(image, ax=ax, location="bottom", pad=0.10, shrink=0.9)
        colorbar.set_label("L2 prediction error")
        env.close()

    random_figure.savefig(output / "random_exploration.pdf", bbox_inches="tight")
    rnd_figure.savefig(output / "rnd_exploration.pdf", bbox_inches="tight")
    random_figure.savefig(output / "random_exploration.png", dpi=160, bbox_inches="tight")
    rnd_figure.savefig(output / "rnd_exploration.png", dpi=160, bbox_inches="tight")
    plt.close("all")
    (root / "results" / "section2" / "dataset_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
