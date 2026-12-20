"""Verify the three fixed-budget CQL runs, replay final evaluations and plot returns."""
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from sjtuRL2026 import envs
from sjtuRL2026.agents import agents
from sjtuRL2026.infrastructure import pytorch_util as ptu
from scripting_utils import make_config


def verify(tag, lr):
    ptu.init_gpu(use_gpu=False)
    root = Path(__file__).resolve().parents[2]
    with (root / 'datasets/pointmass_hard_rnd.pkl').open('rb') as f:
        source = pickle.load(f)
    steps = np.arange(21) * 10000
    runs = []
    curves = []
    for seed in (1, 2, 3):
        directory = sorted((root / 'data').glob(f'hw5_finetune_section4_{tag}_seed{seed}_*'))[-1]
        record = json.loads((directory / 'run_summary.json').read_text())
        assert record['seed'] == seed and record['offline_steps'] == record['online_steps'] == 100000
        assert record['offline_data_preserved'] and record['final_buffer_size'] == 110000
        with (directory / 'replay_buffer.pkl').open('rb') as f:
            buffer = pickle.load(f)
        assert len(buffer) == 110000
        for field in ('observations', 'actions', 'next_observations', 'rewards', 'dones'):
            np.testing.assert_array_equal(getattr(source, field), getattr(buffer, field)[:10000])
        logs = [json.loads(line) for line in (directory / 'scalar_data.jsonl').read_text().splitlines()]
        for name, start, end in [('critic_learning_rate', .001, lr), ('cql_alpha', 1., .1)]:
            entries = [row for row in logs if row['name'] == name]
            assert entries and entries[-1]['step'] == 200000
            for row in entries:
                assert np.isclose(row['value'], start if row['step'] <= 100000 else end)
        eps = [row for row in logs if row['name'] == 'epsilon']
        assert eps and eps[0]['step'] > 100000
        for row in eps:
            assert np.isclose(row['value'], max(.05, .3 - .25 * (row['step'] - 100001) / 50000))
        evaluations = record['evaluations']
        np.testing.assert_array_equal([e['step'] for e in evaluations], steps)
        np.testing.assert_array_equal([e['online_steps'] for e in evaluations], np.maximum(steps-100000, 0))
        returns = np.array([e['returns'] for e in evaluations])
        assert returns.shape == (21, 50)
        curve = returns.mean(axis=1)
        np.testing.assert_allclose(curve, [e['mean_return'] for e in evaluations])
        config = make_config(root / record['config_file'])
        env = config['make_env']()
        assert env.spec.id == 'PointmassHard-v0'
        agent = agents['cql'](env.observation_space.shape, env.action_space.n, **config['agent_kwargs'])
        agent.load_state_dict(torch.load(directory / 'agent.pt', map_location='cpu')['agent_state_dict'])
        np.random.seed(seed + 300000)
        for expected in returns[-1]:
            obs = env.reset()
            total = 0
            for t in range(1, 101):
                obs, reward, done, info = env.step(agent.get_action(obs))
                total += reward
                if done:
                    break
            assert done and total == expected == info['episode']['r'] == -t + int(reward == 0)
        env.close()
        curves.append(curve)
        runs.append(dict(seed=seed, directory=str(directory.relative_to(root)), offline=curve[10],
                         final=curve[-1], final_successes=int((returns[-1] > -100).sum()),
                         last_five=curve[-5:].tolist(), final_replayed=True))
    mean = np.mean(curves, axis=0)
    stats = dict(runs=runs, steps=steps.tolist(), mean=mean.tolist(), late_mean=mean[-5:].mean())
    (root / f'results/section4/{tag}_summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(tag, mean[10], mean[-5:], stats['late_mean'], [run['final_successes'] for run in runs])
    return steps, np.array(curves), runs


def main():
    steps, low, first = verify('refit', .0001)
    _, high, second = verify('refit3', .0003)
    np.testing.assert_array_equal(low[:, :11], high[:, :11])
    root = Path(__file__).resolve().parents[2]
    for a, b in zip(first, second):
        def load(run):
            return torch.load(root / run['directory'] / 'offline_agent.pt', map_location='cpu')['agent_state_dict']
        left, right = load(a), load(b)
        assert left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)
    fig, ax = plt.subplots(figsize=(8.6, 3.8), constrained_layout=True)
    ax.axvspan(0, 100, color='#eff2f6')
    ax.plot(steps[:11]/1000, low.mean(0)[:11], 'o-', lw=2, ms=3, color='#34475c', label='Offline CQL')
    for curves, color, label in [(low, '#c16824', 'Online LR = 0.0001'),
                                 (high, '#007d78', 'Online LR = 0.0003')]:
        x = steps[10:]/1000
        y = curves[:, 10:]
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.14, lw=0)
        ax.plot(x, y.mean(0), 'o-', lw=2, ms=3, color=color, label=label)
    ax.axvline(100, color='#404040', ls='--', lw=1.2)
    ax.text(102, -29, 'Online begins', va='center')
    ax.set(xlim=(0, 200), ylim=(-104, -24), xlabel='Training iterations (thousands)',
           ylabel='Mean evaluation return')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='lower right', ncol=1)
    fig.savefig(root / 'template/figures/online_refit.png', dpi=200)


if __name__ == '__main__':
    main()
