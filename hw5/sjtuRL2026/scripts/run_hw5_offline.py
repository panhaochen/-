import pickle
import time
import argparse

from sjtuRL2026.agents.dqn_agent import DQNAgent
import sjtuRL2026.env_configs
from sjtuRL2026.envs import Pointmass

import os
import time

import gym
from gym import wrappers
import numpy as np
import torch
from sjtuRL2026.infrastructure import pytorch_util as ptu
import tqdm

from sjtuRL2026.agents import agents
from sjtuRL2026.infrastructure import utils
from sjtuRL2026.infrastructure.logger import Logger
from sjtuRL2026.infrastructure.replay_buffer import MemoryEfficientReplayBuffer, ReplayBuffer

from scripting_utils import make_logger, make_config

MAX_NVIDEO = 2


def run_training_loop(config: dict, logger: Logger, args: argparse.Namespace):
    # set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    # make the gym environment
    env = config["make_env"]()
    discrete = isinstance(env.action_space, gym.spaces.Discrete)

    assert discrete, "DQN only supports discrete action spaces"

    agent_cls = agents[config["agent"]]
    agent = agent_cls(
        env.observation_space.shape,
        env.action_space.n,
        **config["agent_kwargs"],
    )

    ep_len = env.spec.max_episode_steps or env.max_episode_steps

    with open(os.path.join(args.dataset_dir, f"{config['dataset_name']}.pkl"), "rb") as f:
        dataset = pickle.load(f)

    def evaluate(completed_steps):
        # Keep evaluation randomness separate from offline minibatch sampling.
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        np.random.seed(args.seed + 100000 + completed_steps)
        torch.manual_seed(args.seed + 100000 + completed_steps)
        try:
            trajectories = utils.sample_n_trajectories(
                env, agent, args.num_eval_trajectories, ep_len,
            )
            returns = [t["episode_statistics"]["r"] for t in trajectories]
            lengths = [t["episode_statistics"]["l"] for t in trajectories]
            logger.log_scalar(np.mean(returns), "eval_return", completed_steps)
            logger.log_scalar(np.mean(lengths), "eval_ep_len", completed_steps)
            logger.log_scalar(np.std(returns), "eval/return_std", completed_steps)
            logger.log_scalar(np.max(returns), "eval/return_max", completed_steps)
            logger.log_scalar(np.min(returns), "eval/return_min", completed_steps)
            if args.num_render_trajectories > 0:
                logger.log_figures(
                    [env.unwrapped.plot_trajectory(t["next_observation"])
                     for t in trajectories[:args.num_render_trajectories]],
                    "trajectories", completed_steps, "eval",
                )
            logger.flush()
        finally:
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    evaluate(0)
    for step in tqdm.trange(config["training_steps"], dynamic_ncols=True):
        # Train with offline RL
        batch = dataset.sample(config["batch_size"])

        batch = {
            k: ptu.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in batch.items()
        }

        metrics = agent.update(
            batch["observations"],
            batch["actions"],
            batch["rewards"],
            batch["next_observations"],
            batch["dones"],
            step,
        )

        completed_steps = step + 1
        if completed_steps == 1 or completed_steps % args.log_interval == 0:
            for k, v in metrics.items():
                logger.log_scalar(v, k, completed_steps)
        
        if completed_steps % args.eval_interval == 0 or completed_steps == config["training_steps"]:
            evaluate(completed_steps)

    torch.save({"agent_state_dict": agent.state_dict(), "config_file": args.config_file,
                "seed": args.seed, "training_steps": config["training_steps"],
                "dataset_name": config["dataset_name"]}, os.path.join(logger._log_dir, "agent.pt"))
    env.close()
    logger.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", "-cfg", type=str, required=True)

    parser.add_argument("--eval_interval", "-ei", type=int, default=10000)
    parser.add_argument("--num_eval_trajectories", "-neval", type=int, default=10)
    parser.add_argument("--num_render_trajectories", "-nvid", type=int, default=0)

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no_gpu", "-ngpu", action="store_true")
    parser.add_argument("--which_gpu", "-gpu_id", default=0)
    parser.add_argument("--log_interval", type=int, default=1)

    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--run_name", type=str, default=None)

    args = parser.parse_args()

    # create directory for logging
    logdir_prefix = "hw5_offline_"  # keep for autograder

    config = make_config(args.config_file)
    if args.run_name is not None:
        config["log_name"] = args.run_name
    logger = make_logger(logdir_prefix, config)

    run_training_loop(config, logger, args)


if __name__ == "__main__":
    main()
