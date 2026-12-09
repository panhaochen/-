# Assignment 5: Exploration Strategies and Offline Reinforcement Learning

2026 秋季 · 增强学习2班。在本班 Canvas 的 HW5 提交一份编译成功的 PDF 报告，不限制编译器。不交代码、数据、日志或 TeX 源文件。截止时间见 Canvas。
提交入口：[https://oc.sjtu.edu.cn/courses/95065/assignments](https://oc.sjtu.edu.cn/courses/95065/assignments)

---

## 1. Coding Overview

This section requires you to implement and evaluate a pipeline for exploration and offline learning. You will first implement an exploration method called random network distillation (RND) and collect data using this exploration procedure, then perform offline training on the data collected via RND using conservative Q-learning (CQL), Advantage Weighted Actor Critic (AWAC), and Implicit Q-Learning (IQL).

This assignment will be easier to run on a CPU as we will be using gridworld domains of varying difficulties. The questions require multiple runs of offline RL training, which can take quite a long time as we ask you to analyze the empirical significance of specific hyperparameters and sweep over them. We would highly recommend starting early.

### Experiment Requirements

- **Seeds:** 每项必做实验至少使用 1 个随机种子，并在报告中注明所用种子（默认值为 1）。如果结果与预期不符，可以保持数据和其他实验设置不变，更换随机种子重复实验，以判断现象是否稳定。若复跑，请报告各次结果或其均值及波动，不要只选符合预期的一次。
- **Smoke tests:** Short configs are provided in `experiments/smoke/`. Run them
  before starting the full experiments to verify that your implementations execute
  without errors. Smoke-test results must not be used as report results.
- **Parallel execution:** After the necessary RND datasets have been generated,
  independent offline experiments and hyperparameter settings may be run in
  parallel. Use distinct config and dataset names and stay within your machine's
  CPU/GPU and memory limits.

### 1.1 File Overview

You will be writing new code in the following agent files:

- `random_agent.py`
- `rnd_agent.py`
- `dqn_agent.py`
- `cql_agent.py`
- `awac_agent.py`
- `iql_agent.py`

You will also complete the offline-to-online transition in
`sjtuRL2026/scripts/run_hw5_finetune.py`.

### 1.2 Environments

We will consider some stochastic dynamics, discrete-action gridworld environments of varying difficulty:

- **Easy:** requires following two hallways with a right turn in the middle.
- **Medium:** a maze requiring multiple turns.
- **Hard:** a four-rooms task requiring navigating between multiple rooms through narrow passages to reach the goal location.

The environment has:
- **Action space:** 5 discrete actions (stay, up, down, left, right)
- **Observation:** 2D position (normalized $[0, 1] \times [0, 1]$)
- **Reward:** -1 per step, 0 for reaching goal (sparse)

### 1.3 Random Network Distillation (RND)

The RND algorithm encourages exploration by asking the exploration policy to more frequently undertake transitions where the prediction error of a random neural network function is high.

Let $f^*_\theta(s')$ be a randomly chosen vector-valued function represented by a neural network. RND trains another neural network $\hat{f}_\phi(s')$ to match the predictions of $f^*_\theta(s')$ under the distribution of datapoints in the buffer:

$$
\phi^* = \arg\min_\phi \mathbb{E}_{s, a, s' \sim D} \left[ \underbrace{\|\hat{f}_\phi(s') - f^*_\theta(s')\|}_{E_\phi(s')} \right]
$$

If a transition $(s, a, s')$ is in the distribution of the data buffer, the prediction error $E_\phi(s')$ is expected to be small. For unseen state-action tuples it is expected to be large.

In this assignment, the RND prediction error is used directly as an intrinsic reward.
A single DQN critic learns the return under this intrinsic reward.

### 1.4 Conservative Q-Learning (CQL)

The goal of CQL is to prevent overestimation of the policy value. A conservative, lower-bound Q-function is learned by additionally minimizing Q-values alongside a standard Bellman error objective. This is done by augmenting Q-function training with a regularizer that minimizes the soft-maximum of the Q-values and maximizes the Q-value on the state-action pair seen in the dataset:

$$
\text{CQL regularizer:} \quad \alpha \left[ \frac{1}{N} \sum_{i=1}^{N} \left( \log\left(\sum_a \exp(Q(s_i, a))\right) - Q(s_i, a_i) \right) \right]
$$

### 1.5 Advantage Weighted Actor Critic (AWAC)

AWAC augments the training of the policy by utilizing the following actor update:

$$
\theta \leftarrow \arg\max_\theta \mathbb{E}_{s, a \sim \mathcal{B}} \left[ \log \pi_\theta(a \mid s) \exp\left(\frac{1}{\lambda} A^{\pi_k}(s, a)\right) \right]
$$

This update is similar to weighted behavior cloning. With a well-formed Q estimate, we weight the policy towards selecting actions that are high under our learnt Q function — the agent regresses onto high-advantage actions with a large weight, while almost ignoring low-advantage actions. This actor update amounts to weighted maximum likelihood (i.e., supervised learning), where the targets are obtained by re-weighting the state-action pairs observed in the current dataset by the predicted advantages from the learned critic, without explicitly learning any parametric behavior model, simply sampling $(s, a)$ from the replay buffer $\beta$.

The Q function is learnt with a Temporal Difference (TD) Loss:

$$
\mathbb{E}_D \left[ \left( Q(s, a) - \left(r(s, a) + \gamma \mathbb{E}_{a' \sim \pi}[Q_{\phi_{k-1}}(s', a')]\right) \right)^2 \right]
$$

Note that next actions $a'$ are sampled from the learned policy $\pi$, meaning that OOD actions will not be sampled if $\pi$ does a good job of fitting the (weighted) behavior policy.

### 1.6 Implicit Q-Learning (IQL)

IQL decouples the problem of learning the critic from the policy learning by using an implicit Bellman backup rather than explicitly considering the backup under a particular policy. It does this by learning an **expectile** of Q, which is a statistic similar to a quantile — a "soft" version of the maximum value attained by a distribution.

For a random variable $X$, the expectile $m_\tau(X)$ is given as to minimize:

$$
\arg\min_{m_\tau} \mathbb{E}_{x \sim X}[L^\tau_2(x - m_\tau)], \quad L^\tau_2(\mu) = |\tau - \mathbf{1}\{\mu \leq 0\}| \cdot \mu^2
$$

This backup will act optimistically with respect to actions taken in the dataset. To avoid being optimistic to state transitions, we learn a separate value function $V(s)$ that performs the optimism, then regress $Q(s, a) \leftarrow r + \gamma V(s')$ with a regular MSE loss. All together:

$$
L_V(\phi) = \mathbb{E}_{(s,a) \sim D} \left[ L^\tau_2(Q_\theta(s, a) - V_\phi(s)) \right]
$$

$$
L_Q(\theta) = \mathbb{E}_{(s,a,s') \sim D} \left[ (r(s, a) + \gamma V_\phi(s') - Q_\theta(s, a))^2 \right]
$$

Note that the critic learning process has two nice properties:
1. It never queries out-of-distribution actions, which completely avoids the OOD overestimation issue.
2. It can be conducted without an actor update, so you can first train a critic and then only train the actor at the end.

The actor update is decoupled from the critic update (hence *implicit* Q-learning), and is learned with the same objective as AWAC:

$$
L_\pi(\psi) = -\mathbb{E}_{s, a \sim \mathcal{B}} \left[ \log \pi_\psi(a \mid s) \exp\left(\frac{1}{\lambda} A^{\pi_k}(s, a)\right) \right]
$$

### 1.7 Relevant Literature

- [Conservative Q-Learning for Offline Reinforcement Learning (CQL)](https://arxiv.org/abs/2006.04779)
- [Accelerating Online Reinforcement Learning with Offline Datasets (AWAC)](https://arxiv.org/abs/2006.09359)
- [Offline Reinforcement Learning with Implicit Q-Learning (IQL)](https://arxiv.org/abs/2110.06169)
- [Exploration by Random Network Distillation (RND)](https://arxiv.org/abs/1810.12894)

---

## 2. Exploration

In RL, our agent needs to see high-reward transitions at some point during training to understand that they exist. Your previous assignments (PG, DQN, SAC) have just used random exploration, possibly with some state-dependent noise (like in SAC). Here, you'll instead implement a policy that explicitly maximizes state coverage to explore the entire space.

Later, we'll use data collected from these exploration policies with several different offline RL algorithms.

### 2.1 Running a Random Policy

Just to get a sense for the three environments, implement `get_action` for the `RandomAgent` in `random_agent.py`. Run the random policy to generate random exploration in each of the three environments:

```
python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_easy_random.yaml \
  --dataset_dir datasets/

python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_medium_random.yaml \
  --dataset_dir datasets/

python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_hard_random.yaml \
  --dataset_dir datasets/
```

These scripts save final dataset visualizations in `exploration_visualization/`.
Intermediate scalar logs and figures are saved under `data/`.

#### Deliverables

Include the final dataset visualization in your report.

### 2.2 Random Network Distillation

**What you will implement:** the RND algorithm for exploration. You will need to change `sjtuRL2026/agents/rnd_agent.py`. In addition, you should also thoroughly read through the training scheme in `run_hw5_explore.py`. It's very similar to the DQN training scheme from HW3.

Implement the RND prediction network update and use its prediction error as the
intrinsic reward for DQN. The provided exploration schedule uses an epsilon-greedy
policy with respect to the intrinsic-reward critic.

The experiment logs contain visualizations of RND error computed at each point in the environment as well as a scatter plot of visited states. As exploration progresses, a working RND algorithm should accumulate **low error in all reachable states** and **high error in unreachable states** (e.g. walls).

First, make sure your RND implementation works in the easy environment. Then, run it in all three environments:

```
python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_easy_rnd.yaml \
  --dataset_dir datasets/

python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_medium_rnd.yaml \
  --dataset_dir datasets/

python sjtuRL2026/scripts/run_hw5_explore.py \
  -cfg experiments/exploration/pointmass_hard_rnd.yaml \
  --dataset_dir datasets/
```

#### Deliverables

Include the visualizations (RND error map and scatter plot of visited states) in your final report. These visualizations, particularly the RND error map, will be very helpful for debugging!

---

## 3. Offline RL

### 3.1 CQL

Now that we have implemented RND for collecting exploration data that is (likely) useful for performing exploitation, we will perform offline RL on this dataset and see how close the resulting policy is to the optimal policy.

**What you will implement:** Conservative Q-learning in `sjtuRL2026/agents/cql_agent.py`.

Then, run both a standard DQN agent and your new CQL agent in the offline setting with the datasets you collected earlier:

```
python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_easy_dqn.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_easy_cql.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_dqn.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_cql.yaml \
  --dataset_dir datasets
```

#### Deliverables

On the Medium environment, run the CQL sweep with exactly
$\alpha \in \{0, 0.1, 1, 10\}$. Show both resulting Q-values and evaluation
performances in a plot. In the caption, describe how the $\alpha$ parameter affects
training and performance in offline RL.

### 3.2 Policy Constraint Methods: IQL and AWAC

While CQL regularizes actions towards those found in the dataset by decreasing OOD Q-values, AWAC learns an in-distribution policy directly by performing weighted behavior cloning on the dataset.

**What you will implement:** AWAC in `sjtuRL2026/agents/awac_agent.py`, and IQL in `sjtuRL2026/agents/iql_agent.py`.

Compare them using the IQL and AWAC configuration files in the `experiments/` directory:

```
python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_medium_iql.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_hard_awac.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_hard_cql.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_hard_dqn.yaml \
  --dataset_dir datasets

python sjtuRL2026/scripts/run_hw5_offline.py \
  -cfg experiments/offline/pointmass_hard_iql.yaml \
  --dataset_dir datasets
```

#### Deliverables

Report evaluation curves for both IQL and AWAC approaches. Compare with DQN and CQL on the Hard environment.

### 3.3 Data Ablations

Compare the performance of offline RL under several different sizes of dataset.

Choose exactly one environment, either Medium or Hard. On that environment, run
RND with `total_steps` of **1000, 5000, 10000, and 20000**, creating a new dataset
for each variation. Then, train a CQL agent on each dataset and report its
performance. You do not need to repeat this ablation on both environments.

#### Deliverables

Report performance and evaluation curves for CQL trained on each dataset size.

---

## 4. Online Fine-Tuning

So far we only support training an algorithm purely offline, using data collected in a previous run.

**What you will implement:** In `sjtuRL2026/scripts/run_hw5_finetune.py`, implement online fine-tuning by:
1. Loading an offline dataset
2. Taking a fixed number of training steps with an offline RL algorithm of your choice (IQL, CQL, or AWAC)
3. Switching to online learning while keeping all data in the dataset to initialize your replay buffer

An example configuration is provided in `experiments/finetuning/pointmass_hard_cql_finetune.yaml`.

```
python sjtuRL2026/scripts/run_hw5_finetune.py \
  -cfg experiments/finetuning/pointmass_hard_cql_finetune.yaml \
  --dataset_dir datasets
```

With online fine-tuning, your policy should be able to (stably) reach high reward (at least **-20**) on PointmassHard-v0.

#### Deliverables

Report results as evaluation returns, clearly indicating the point at which online fine-tuning begins.

---

## 5. Submission

### Submitting the Report

Submit only **one PDF report** to **HW5** on the course submission portal. You do not need to upload code, logs, datasets, or a separate `submit.zip` file.

You may use `template/hw5.tex` as your report template. A simple workflow is to upload the `.tex` file to Overleaf, fill in your answers and figures, compile it on Overleaf, and submit the generated PDF. You do not need to submit the `.tex` source file.

The following snippet is only an example. Replace the filename and caption with your own experiment plot. After uploading a plot image to a `figures/` folder in the same Overleaf project, you can insert it with:

```tex
\begin{figure}[H]
    \centering
    \includegraphics[width=0.75\textwidth]{figures/cql_eval_curve.png}
    \caption{Evaluation return curve for CQL.}
    \label{fig:cql-eval}
\end{figure}
```

Your PDF report should be self-contained and include:

- The required exploration visualizations for random exploration and RND.
- The required offline RL plots and comparisons for CQL, IQL, AWAC, and DQN.
- The dataset-size ablation results.
- The online fine-tuning evaluation curve, clearly marking where online fine-tuning begins.
- Brief implementation notes describing the main changes you made and the commands/configurations used to generate each result.

The report should be clear enough for the teaching staff to understand and grade your results without inspecting your local code or log files.

---

*This Markdown file mirrors the LaTeX/PDF homework writeup; mathematical expressions keep LaTeX notation.*
