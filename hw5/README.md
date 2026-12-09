# HW5：探索策略与离线强化学习

2026 秋季 · 增强学习2班。在本班 Canvas 的 HW5 提交一份编译成功的 PDF 报告，不限制编译器。不交代码、数据、日志或 TeX 源文件。截止时间见 Canvas。

题面和模板在 template/。使用自己的 HW3 DQN 实现；本作业可用 CPU，无需购买 GPU。

## Setup

Use Python 3.8-3.10. In the `hw5` folder, install the dependencies and package:

```bash
pip install -r requirements.txt
pip install -e .
```

DQN agent (`dqn_agent.py`) requires you to paste in your HW3 DQN implementation.

Experiment scalars are written to `data/<experiment>/scalar_data.jsonl`, and figures
are written to `data/<experiment>/figures/`. See `example_parse_logs.py` for a small
plotting example.

## Experiment policy

- 每项必做实验至少使用 1 个随机种子，并在报告中注明所用种子（默认值为 1）。如果结果与预期不符，可以保持数据和其他实验设置不变，更换随机种子重复实验，以判断现象是否稳定。若复跑，请报告各次结果或其均值及波动，不要只选符合预期的一次。
- Use the short configs in `experiments/smoke/` to check that each implementation
  runs without errors. Smoke-test results are not valid report results.
- Independent experiments may be run in parallel after their required dataset has
  been generated. Make sure each process uses a distinct config and output dataset
  name.

Recommended smoke-test order:

```bash
python sjtuRL2026/scripts/run_hw5_explore.py -cfg experiments/smoke/pointmass_easy_random_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_explore.py -cfg experiments/smoke/pointmass_easy_rnd_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_offline.py -cfg experiments/smoke/pointmass_easy_dqn_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_offline.py -cfg experiments/smoke/pointmass_easy_cql_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_offline.py -cfg experiments/smoke/pointmass_easy_awac_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_offline.py -cfg experiments/smoke/pointmass_easy_iql_smoke.yaml --dataset_dir datasets/
python sjtuRL2026/scripts/run_hw5_finetune.py -cfg experiments/smoke/pointmass_easy_cql_finetune_smoke.yaml --dataset_dir datasets/
```

## Complete the code

There are TODOs in these files:

- `sjtuRL2026/agents/random_agent.py`
  - `get_action()`: return a random action from the discrete action space

- `sjtuRL2026/agents/dqn_agent.py`
  - `get_action()`: epsilon-greedy action selection from critic
  - `compute_critic_loss()`: DQN loss computation (paste from HW3)
  - `update()`: update critic and periodically update target network (paste from HW3)

- `sjtuRL2026/agents/rnd_agent.py`
  - `update_rnd()`: compute MSE loss between RND prediction network and frozen target network
  - `update()`: compute RND bonus (prediction error), modify rewards, then call parent DQN update

- `sjtuRL2026/agents/cql_agent.py`
  - `compute_critic_loss()`: add CQL penalty term: `alpha * [log(sum(exp(Q(s,a)))) - Q(s, a_i)]`

- `sjtuRL2026/agents/awac_agent.py`
  - `compute_critic_loss()`: compute actor distribution over next actions, E[Q(s,a)], TD target, and Q loss
  - `compute_advantage()`: compute advantage = Q(s,a) - E_pi[Q(s,a)]
  - `update_actor()`: AWAC weighted behavior cloning loss with exp(advantage / temperature)

- `sjtuRL2026/agents/iql_agent.py`
  - `compute_advantage()`: IQL advantage using value network V(s)
  - `update_q()`: update Q(s,a) using V(s') targets (standard MSE)
  - `iql_expectile_loss()`: compute expectile regression loss
  - `update_v()`: update V(s) using expectile loss against Q(s,a) targets

- `sjtuRL2026/scripts/run_hw5_finetune.py`
  - `run_training_loop()`: implement offline-to-online transition by loading the dataset, training offline, then collecting online data

See the [assignment writeup](hw5_writeup.md) and
[report template](template/hw5.tex) for the full instructions.
