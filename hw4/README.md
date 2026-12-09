# 增强学习2班 · HW4 · 2026 Fall

**2026 年 11 月 20 日晚开放，12 月 4 日 23:59 截止（北京时间）。只提交一份编译成功的 PDF 报告，不限制编译器；不提交代码、数据、模型、日志或 TeX 源文件。**

## Setup

See `installation.md` for environment setup. If your HW3 environment is ready, reuse it and run `pip install -e .` in this HW4 folder.

If you need HW3 SAC implementation for Problem 6 (MBPO), copy your `soft_actor_critic.py` from your own completed HW3 into `sjtuRL2026/agents/soft_actor_critic.py`.


## Complete the code

There are TODOs in these files:

- `sjtuRL2026/agents/model_based_agent.py`
  - `update()`: train dynamics model, normalize inputs (obs+acs) and outputs (obs deltas), compute MSE loss
  - `update_statistics()`: compute and store mean/std of obs_acs and obs_delta for normalization
  - `get_dynamics_predictions()`: predict next_obs using dynamics model, remember to unnormalize outputs
  - `evaluate_action_sequences()`: roll out action sequences through ensemble of dynamics models, accumulate rewards
  - `get_action()` (CEM branch): implement Cross-Entropy Method for action selection

- `sjtuRL2026/scripts/run_hw4.py`
  - `collect_mbpo_rollout()`: collect a rollout using SAC actor + learned dynamics model (for MBPO)
  - iteration 0 data collection: collect `initial_batch_size` transitions with random policy (`utils.RandomPolicy` + `utils.sample_trajectories`)
  - subsequent data collection: collect `batch_size` transitions with `actor_agent`
  - dynamics model training loop: train each ensemble model with a *different* batch from replay buffer

See [hw4_template.tex](hw4_template.tex) for the full writeup and report template. Students may upload this `.tex` file to Overleaf, fill in answers and figures, compile it to PDF, and submit only the generated PDF to HW4: https://oc.sjtu.edu.cn/courses/95065/assignments
