import time
import argparse
import pickle

from sjtuRL2026.agents import agents as agent_types
from sjtuRL2026.envs import Pointmass

import os
import time

import gym
import numpy as np
import torch
from sjtuRL2026.infrastructure import pytorch_util as ptu
import tqdm

from sjtuRL2026.infrastructure import utils
from sjtuRL2026.infrastructure.logger import Logger
from sjtuRL2026.infrastructure.replay_buffer import ReplayBuffer

from scripting_utils import make_logger, make_config
from run_hw5_explore import visualize

MAX_NVIDEO = 2


def initialize_replay_buffer(dataset, online_steps):
    """Copy every stored offline transition, with room for all online samples."""
    count = min(len(dataset), dataset.max_size)
    if count == 0:
        raise ValueError("The offline dataset must contain transitions")
    indices = np.arange(len(dataset) - count, len(dataset)) % dataset.max_size
    replay_buffer = ReplayBuffer(capacity=count + online_steps)
    replay_buffer.batched_insert(
        observations=dataset.observations[indices],
        actions=dataset.actions[indices],
        rewards=dataset.rewards[indices],
        next_observations=dataset.next_observations[indices],
        dones=dataset.dones[indices],
    )
    return replay_buffer


def apply_online_settings(agent, config):
    """Apply phase-specific hyperparameters only when online interaction begins."""
    if "online_cql_alpha" in config:
        if not hasattr(agent, "cql_alpha"):
            raise ValueError("online_cql_alpha requires a CQL agent")
        agent.cql_alpha = float(config["online_cql_alpha"])
    if "online_critic_learning_rate" in config:
        learning_rate = float(config["online_critic_learning_rate"])
        for group in agent.critic_optimizer.param_groups:
            group["lr"] = learning_rate
        agent.lr_scheduler.base_lrs = [learning_rate] * len(agent.critic_optimizer.param_groups)


def get_online_epsilon(config, schedule, step):
    if "online_epsilon_initial" not in config:
        return schedule.value(step) if schedule is not None else 0.0
    initial = float(config["online_epsilon_initial"])
    final = float(config.get("online_epsilon_final", initial))
    duration = max(1, int(config.get("online_epsilon_decay_steps", 1)))
    fraction = min(step / duration, 1.0)
    return initial + fraction * (final - initial)


def run_training_loop(config: dict, logger: Logger, args: argparse.Namespace):
    import json
    import matplotlib.pyplot as plt

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)
    env = config["make_env"]()
    eval_env = config["make_env"]()
    assert isinstance(env.action_space, gym.spaces.Discrete)
    exploration_schedule = config.get("exploration_schedule")
    agent = agent_types[config["agent"]](
        env.observation_space.shape, env.action_space.n, **config["agent_kwargs"],
    )
    initial_alpha = getattr(agent, "cql_alpha", None)
    initial_learning_rate = agent.critic_optimizer.param_groups[0]["lr"]
    total_steps = config["total_steps"]
    num_offline_steps = config["offline_steps"]
    if not 0 <= num_offline_steps < total_steps:
        raise ValueError("Require 0 <= offline_steps < total_steps")
    dataset_path = os.path.join(args.dataset_dir, f"{config['dataset_name']}.pkl")
    with open(dataset_path, "rb") as source:
        dataset = pickle.load(source)
    replay_buffer = initialize_replay_buffer(dataset, total_steps - num_offline_steps)
    initial_size = len(replay_buffer)
    ep_len = env.spec.max_episode_steps or env.max_episode_steps
    observation = env.reset()
    recent_observations = []
    evaluation_records = []
    online_steps = 0

    def evaluate(completed_steps):
        numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
        np.random.seed(args.seed + 100000 + completed_steps)
        torch.manual_seed(args.seed + 100000 + completed_steps)
        try:
            trajectories = utils.sample_n_trajectories(
                eval_env, agent, args.num_eval_trajectories, ep_len,
            )
            returns = [float(t["episode_statistics"]["r"]) for t in trajectories]
            logger.log_scalar(np.mean(returns), "eval_return", completed_steps)
            logger.log_scalar(np.std(returns), "eval/return_std", completed_steps)
            logger.log_scalar(np.min(returns), "eval/return_min", completed_steps)
            logger.log_scalar(np.max(returns), "eval/return_max", completed_steps)
            logger.log_scalar(np.mean([t["episode_statistics"]["l"] for t in trajectories]),
                              "eval_ep_len", completed_steps)
            evaluation_records.append({"step": completed_steps, "online_steps": online_steps,
                                       "returns": returns, "mean_return": float(np.mean(returns)),
                                       "std_return": float(np.std(returns))})
            logger.flush()
        finally:
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    def save_checkpoint(completed_steps, filename):
        state = {"agent_state_dict": agent.state_dict(), "seed": args.seed,
                 "completed_steps": completed_steps, "offline_steps": num_offline_steps,
                 "online_steps": online_steps, "config_file": args.config_file,
                 "dataset_name": config["dataset_name"],
                 "cql_alpha": getattr(agent, "cql_alpha", None),
                 "critic_learning_rate": agent.critic_optimizer.param_groups[0]["lr"]}
        for name in ("critic_optimizer", "actor_optimizer", "value_critic_optimizer", "lr_scheduler"):
            if hasattr(agent, name):
                state[name] = getattr(agent, name).state_dict()
        torch.save(state, os.path.join(logger._log_dir, filename))

    evaluate(0)
    started = time.perf_counter()
    for step in tqdm.trange(total_steps, dynamic_ncols=True):
        epsilon = None
        if step == num_offline_steps:
            apply_online_settings(agent, config)
        if step >= num_offline_steps:
            epsilon = get_online_epsilon(config, exploration_schedule, online_steps)
            action = agent.get_action(observation, epsilon=epsilon)
            next_observation, reward, done, info = env.step(action)
            next_observation = np.asarray(next_observation)
            replay_buffer.insert(observation=observation, action=action, reward=reward,
                                 next_observation=next_observation,
                                 done=bool(done and not info.get("TimeLimit.truncated", False)))
            recent_observations.append(observation)
            online_steps += 1
            if done:
                logger.log_scalar(info["episode"]["r"], "train_return", step + 1)
                logger.log_scalar(info["episode"]["l"], "train_ep_len", step + 1)
                observation = env.reset()
            else:
                observation = next_observation

        batch = ptu.from_numpy(replay_buffer.sample(config["batch_size"]))
        update_info = agent.update(batch["observations"], batch["actions"], batch["rewards"],
                                   batch["next_observations"], batch["dones"], step)
        completed_steps = step + 1
        if completed_steps == 1 or completed_steps % args.log_interval == 0:
            update_info.update(buffer_size=len(replay_buffer), online_steps=online_steps)
            update_info["critic_learning_rate"] = agent.critic_optimizer.param_groups[0]["lr"]
            if hasattr(agent, "cql_alpha"):
                update_info["cql_alpha"] = agent.cql_alpha
            if epsilon is not None:
                update_info["epsilon"] = epsilon
            for name, value in update_info.items():
                logger.log_scalar(value, name, completed_steps)
            logger.flush()
        if (completed_steps % args.eval_interval == 0 or completed_steps == num_offline_steps
                or completed_steps == total_steps):
            evaluate(completed_steps)
        if completed_steps == num_offline_steps:
            assert len(replay_buffer) == initial_size and online_steps == 0
            save_checkpoint(completed_steps, "offline_agent.pt")
        if online_steps and online_steps % args.visualize_interval == 0:
            logger.log_figure(visualize(env.unwrapped, agent, np.stack(recent_observations)),
                              "exploration_trajectories", completed_steps, "eval")
            recent_observations = []

    assert len(replay_buffer) == initial_size + online_steps
    # Capacity is large enough that the original data remains an unchanged prefix.
    for field in ("observations", "actions", "rewards", "next_observations", "dones"):
        np.testing.assert_array_equal(getattr(replay_buffer, field)[:initial_size],
                                      getattr(dataset, field)[np.arange(len(dataset) - initial_size,
                                                                       len(dataset)) % dataset.max_size])
    save_checkpoint(total_steps, "agent.pt")
    with open(os.path.join(logger._log_dir, "replay_buffer.pkl"), "wb") as target:
        pickle.dump(replay_buffer, target)
    summary = {"config_file": args.config_file, "seed": args.seed,
               "offline_steps": num_offline_steps, "total_steps": total_steps,
               "online_steps": online_steps, "initial_dataset_size": initial_size,
               "final_buffer_size": len(replay_buffer), "offline_data_preserved": True,
               "offline_cql_alpha": initial_alpha, "online_cql_alpha": getattr(agent, "cql_alpha", None),
               "offline_critic_learning_rate": initial_learning_rate,
               "online_critic_learning_rate": agent.critic_optimizer.param_groups[0]["lr"],
               "elapsed_seconds": time.perf_counter() - started, "evaluations": evaluation_records}
    with open(os.path.join(logger._log_dir, "run_summary.json"), "w") as target:
        json.dump(summary, target, indent=2)
    output_dir = "finetuning_visualization"
    os.makedirs(output_dir, exist_ok=True)
    fig = visualize(env.unwrapped, agent, replay_buffer.observations[:len(replay_buffer)])
    fig.suptitle("Fine-tuning state coverage")
    fig.savefig(os.path.join(output_dir, f"{config['log_name']}.png"))
    plt.close(fig)
    env.close()
    eval_env.close()
    logger.close()
    print("Completed fine-tuning. Final mean return:", evaluation_records[-1]["mean_return"])
    print("Offline data preserved; replay buffer size:", len(replay_buffer))


banner = """
======================================================================
Online Fine-Tuning

Fine-tuning algorithm {alg} on the {env} environment.
The offline dataset is loaded from {dataset_dir}.
======================================================================
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", "-cfg", type=str, required=True)

    parser.add_argument("--eval_interval", "-ei", type=int, default=10000)
    parser.add_argument("--visualize_interval", "-vi", type=int, default=1000)
    parser.add_argument("--num_eval_trajectories", "-neval", type=int, default=10)

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no_gpu", "-ngpu", action="store_true")
    parser.add_argument("--which_gpu", "-gpu_id", default=0)
    parser.add_argument("--log_interval", type=int, default=1)

    parser.add_argument("--dataset_dir", type=str, required=True)

    parser.add_argument("--run_name", type=str, default=None)

    args = parser.parse_args()

    # create directory for logging
    logdir_prefix = "hw5_finetune_"  # keep for autograder

    config = make_config(args.config_file)
    if args.run_name is not None:
        config["log_name"] = args.run_name
    logger = make_logger(logdir_prefix, config)

    os.makedirs(args.dataset_dir, exist_ok=True)
    print(
        banner.format(
            env=config["env_name"], alg=config["agent"], dataset_dir=args.dataset_dir
        )
    )

    run_training_loop(config, logger, args)


if __name__ == "__main__":
    main()
