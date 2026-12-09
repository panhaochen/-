# HW4: Model-Based Reinforcement Learning

**增强学习2班 · 2026 Fall**

提交入口：https://oc.sjtu.edu.cn/courses/95065/assignments

北京时间 2026 年 11 月 20 日晚开放，2026 年 12 月 4 日 23:59 截止。只交一份编译成功的 PDF，不限制编译器；不交代码、数据、模型、日志或 TeX 源文件。

环境安装见 `installation.md`。第 6 题使用自己在 HW3 中完成的 SAC 实现。

---

## 1. Introduction

The goal of this assignment is to get experience with model-based reinforcement learning. In general, model-based RL consists of two main parts: learning a dynamics function to model observed state transitions, and then using predictions from that model in some way to decide what to do (e.g., use model predictions to learn a policy, or use model predictions directly in an optimization setup to maximize predicted rewards).

In this assignment, you will get both theoretical and practical experience with model-based RL. In the analysis section, you will analyze the effectiveness of a simple count-based model. Then, in the coding section, you will implement both the process of learning a dynamics model, as well as the process of creating a controller to perform action selection through the use of these model predictions.

---

## 2. Analysis

### Setting

We have a discounted tabular MDP $M = (S, A, P, r, \gamma)$ where $S, A$ are a finite set of states and actions, $P$ is the dynamics model (where $P(\cdot \mid s, a)$ is a probability distribution over states), $r$ is a reward function (where rewards are between $[0, 1]$), and $\gamma \in (0, 1)$ is the discount factor.

### Learning a dynamics model

We consider the most naive model-based algorithm. Suppose we have access to a simulator of the environment, and at each state-action pair $(s, a)$, we call our simulator $N$ times retrieving samples $s' \sim P(\cdot \mid s, a)$. Then, we build a dynamics model of the environment as simply:

$$
\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{N}
$$

where $\text{count}(s, a, s')$ is the number of times we observed $(s, a)$ transitioning to $s'$. For tabular MDP $M$, we can view $\hat{P}$ as a matrix of size $|S||A| \times |S|$.

### Additional notation

Let $\hat{M}$ be an MDP identical to $M$, except where the true dynamics $P$ is replaced by model $\hat{P}$. Let $\hat{V}^\pi, \hat{Q}^\pi, \hat{V}^*, \hat{Q}^*$ denote the value function and state-action value function, and optimal value and state-action value function, in $\hat{M}$, respectively.

### Problem 2.1

In lecture 17, we saw a proof of a lemma called the Simulation Lemma, which states that for any policy $\pi$:

$$
Q^\pi - \hat{Q}^\pi = \gamma (I - \gamma \hat{P}^\pi)^{-1} (P - \hat{P}) V^\pi
$$

Prove the following similar lemma, which we dub the **Alternative Simulation Lemma**:

**(Alternative Simulation Lemma)** For any policy $\pi$, we have:

$$
Q^\pi - \hat{Q}^\pi = \gamma (I - \gamma P^\pi)^{-1} (P - \hat{P}) \hat{V}^\pi
$$

### Problem 2.2

In lecture 17, we saw how to bound $\|Q^\pi - \hat{Q}^\pi\|_\infty$ using the Simulation Lemma and standard concentration arguments. We will attempt to do the same with the Alternative Simulation Lemma derived in Problem 2.1. Which of the following statements (may be multiple) are correct?

**Hint:** A statement is correct if the inequalities referenced are applied correctly, and if their assumptions hold before applying them.

**Hint 2:** For each observed transition from $(s, a)$ to $s'$, you can define a random variable $X = I_{s'} \cdot V$ that is the dot product between $I_{s'} \in \mathbb{R}^{|S|}$ an indicator vector at $s'$ and vector $V \in \mathbb{R}^{|S|}$, and whose expected value is $\mathbb{E}[X] = P(\cdot \mid s, a) \cdot V$. What does Hoeffding's inequality look like when applied to all $N$ observed transitions from $(s, a)$ in this way? Can Hoeffding's inequality be applied for any vector $V$?

1. For any policy $\pi$ and $\delta > 0$, the following holds with probability at least $1 - \delta$,

$$
\|(P - \hat{P})\hat{V}^\pi\|_\infty \leq \max_{s,a} \|P(\cdot \mid s, a) - \hat{P}(\cdot \mid s, a)\|_1 \|\hat{V}^\pi\|_\infty \leq \frac{1}{1 - \gamma} \sqrt{\frac{4|S| \log(|S||A|/\delta)}{N}}
$$

   where we use Hoeffding's inequality and the union bound in the second inequality.

2. For any policy $\pi$ and $\delta > 0$, the following holds with probability at least $1 - \delta$,

$$
\|(P - \hat{P})\hat{V}^\pi\|_\infty \leq \frac{1}{1 - \gamma} \sqrt{\frac{2 \log(2|S||A|/\delta)}{N}}
$$

   using Hoeffding's inequality and the union bound.

3. For $\delta > 0$, the following holds with probability at least $1 - \delta$,

$$
\|(P - \hat{P})V^*\|_\infty \leq \frac{1}{1 - \gamma} \sqrt{\frac{2 \log(2|S||A|/\delta)}{N}}
$$

   where the inequality arises from Hoeffding's inequality and the union bound.

4. For $\delta > 0$, the following holds with probability at least $1 - \delta$,

$$
\|(P - \hat{P})\hat{V}^*\|_\infty \leq \frac{1}{1 - \gamma} \sqrt{\frac{2 \log(2|S||A|/\delta)}{N}}
$$

   where we use Hoeffding's inequality and the union bound.

**Hint 3:** Some people have expressed confusion on how to use Hint 2 in Problem 2.2. Since it wasn't explicitly covered in lecture 17, here is a usage of Hint 2. You can follow the same format where $V$ is replaced with the appropriate vector, and verify if the argument still holds.

Let $V \in \mathbb{R}^{|S|}$ be a vector that does not depend on the observed transitions at all. For each observed transition $i$ from $(s, a)$ to $s'$, define random variable $X_i = I_{s'} \cdot V$ that is the dot product between $I_{s'} \in \mathbb{R}^{|S|}$ an indicator vector at $s'$ and vector $V$. We see that $\mathbb{E}[X_i] = P(\cdot \mid s, a) \cdot V$ and that $0 \leq X_i \leq \|V\|_\infty$. Note that because $V$ does not depend on the observed transitions, all $X_i$ are independent. Note also that $\frac{1}{N} \sum_i X_i = \hat{P}(\cdot \mid s, a) \cdot V$. Therefore, we can use Hoeffding's inequality to conclude that for any $(s, a)$, and with probability at least $1 - \delta / (|S||A|)$, we have:

$$
(P(\cdot \mid s, a) - \hat{P}(\cdot \mid s, a)) \cdot V \leq \sqrt{\frac{2\|V\|_\infty^2 \log(2|S||A|/\delta)}{N}}
$$

---

## 3. Model-Based Reinforcement Learning

We will now provide a brief overview of model-based reinforcement learning (MBRL), and the specific type of MBRL you will be implementing in this homework.

MBRL consists primarily of two aspects: (1) learning a dynamics model and (2) using the learned dynamics models to plan and execute actions that minimize a cost function (or maximize a reward function).

### 3.1 Dynamics Model

In this assignment, you will learn a neural network dynamics model $f_\theta$ of the form:

$$
\hat{\Delta}_{t+1} = f_\theta(s_t, a_t)
$$

which predicts the change in state given the current state and action. So given the prediction $\hat{\Delta}_{t+1}$, you can generate the next prediction with:

$$
\hat{s}_{t+1} = s_t + \hat{\Delta}_{t+1}
$$

You will train $f_\theta$ in a standard supervised learning setup, by performing gradient descent on the following objective:

$$
L(\theta) = \sum_{(s_t, a_t, s_{t+1}) \in D} \|(\underbrace{s_{t+1} - s_t}_{\Delta_{t+1}}) - \hat{\Delta}_{t+1}\|_2^2
$$

In practice, it's helpful to normalize the target of a neural network. So in the code, we'll train the network to predict a normalized version of the change in state:

$$
L(\theta) = \sum_{(s_t, a_t, s_{t+1}) \in D} \|\text{Normalize}(s_{t+1} - s_t) - f_\theta(s_t, a_t)\|_2^2
$$

Since $f_\theta$ is trained to predict the normalized state difference, you generate the next prediction with:

$$
\hat{s}_{t+1} = s_t + \text{Unnormalize}(f_\theta(s_t, a_t))
$$

### 3.2 Action Selection

Given the learned dynamics model, we now want to select and execute actions that maximize a known reward function. Ideally, you would calculate these actions by solving the following optimization:

$$
a_t^* = \arg\min_{a_{t:\infty}} \sum_{t'=t}^{\infty} c(\hat{s}_{t'}, a_{t'}) \quad \text{where } \hat{s}_{t'+1} = \hat{s}_{t'} + f_\theta(\hat{s}_{t'}, a_{t'})
$$

However, this is impractical for two reasons: (1) planning over an infinite sequence of actions is impossible and (2) the learned dynamics model is imperfect, so using it to plan in such an open-loop manner will lead to accumulating errors over time.

Instead, one alternative is to solve the following gradient-free optimization problem:

$$
A^* = \arg\min_{\{A^{(0)}, \ldots, A^{(K-1)}\}} \sum_{t'=t}^{t+H-1} c(\hat{s}_{t'}, a_{t'}) \quad \text{s.t.} \quad \hat{s}_{t'+1} = \hat{s}_{t'} + f_\theta(\hat{s}_{t'}, a_{t'})
$$

where $A^{(k)} = (a_t^{(k)}, \ldots, a_{t+H-1}^{(k)})$ are each a random action sequence of length $H$. This means: consider $K$ random action sequences of length $H$, predict the result using the learned dynamics model $f_\theta$, evaluate the cost/reward, and select the best action sequence. Note that this approach only plans $H$ steps into the future, which prevents accumulating model error, but may not be sufficient for long-horizon tasks.

**Cross-Entropy Method (CEM):** A better alternative to random-shooting is CEM, which iteratively improves the distribution of actions sampled.

1. Randomly initialize $K$ action sequences $A^{(0)}, \ldots, A^{(K-1)}$, like in random-shooting.
2. Choose the $J$ sequences with the highest predicted sum of discounted rewards as the "elite" action sequences.
3. Fit a diagonal Gaussian with the same mean and variance as the "elite" action sequences, and use this as the action sampling distribution for the next iteration.
4. After repeating $M$ times, take the final mean of the Gaussian as the optimized action sequence.

Additionally, since our model is imperfect, we adopt a **model predictive control (MPC)** approach: at every time step, perform random-shooting or CEM to select the best $H$-step action sequence, but then execute only the first action from that sequence before replanning again at the next time step.

### 3.3 On-Policy Data Collection

Although MBRL is in theory off-policy, in practice it will perform poorly without on-policy data. We therefore use on-policy data collection in an iterative algorithm:

```
Algorithm: Model-Based RL with On-Policy Data
1. Run base policy pi_0 (e.g., random policy) to collect D = {(s_t, a_t, s_{t+1})}
2. while not done:
   a. Train f_theta using D
   b. s_t <- current agent state
   c. for rollout number m = 0 to M:
      for timestep t = 0 to T:
        A* = pi_MPC(a_t, s_t)  (obtained from random-shooting or CEM)
        a_t <- first action in A*
        Execute a_t and proceed to next state s_{t+1}
        Add (s_t, a_t, s_{t+1}) to D
```

### 3.4 Ensembles

A simple and effective way to improve predictions is to use an ensemble of models. Rather than training one network $f_\theta$, we'll train $N$ independently initialized networks $\{f_{\theta_n}\}_{n=1}^{N}$. At test time, for each candidate action sequence, we'll generate $N$ independent rollouts and average the rewards of these rollouts to choose the best action sequence.

---

## 4. Code

You will implement the MBRL algorithm described in the previous section.

### 4.1 Overview

You will be implementing a model-based RL agent in `sjtuRL2026/agents/model_based_agent.py`. Make sure to also read the following files:

- `sjtuRL2026/env_configs/mpc_config.py`: generates all of the configuration for the model-based agent.

---

### Problem 1: Dynamics Model Training

**What you will implement:**

Collect a large dataset by executing random actions. Train a neural network dynamics model on this fixed dataset. The implementation here will be for training the dynamics model.

**What code files to fill in:**

1. `sjtuRL2026/agents/model_based_agent.py`: up to (and including) `update_statistics`.
2. `sjtuRL2026/scripts/run_hw4.py`: everything except for `collect_mbpo_rollout` at the top of the file.

**What command to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_0_iter.yaml
```

This config will only run the first iteration without actually evaluating the policy, meaning it will only train the ensemble of dynamics models. The code will produce plots inside your logdir that illustrate the full learning curve of the dynamics models. For the first command, **the loss should go below 0.2 by iteration 500**.

Modify `experiments/mpc/halfcheetah_0_iter.yaml` to change some hyperparameters. Try at least two other configurations of hyperparameters that affect dynamics model training (e.g., number of layers, hidden size, or learning rate).

#### Deliverables

Submit the learning curve for 3 runs total: the initial run with provided hyperparameters as well as 2 of your own.

Note: for these learning curves, just copy the png images produced by the code.

---

### Problem 2: Action Selection (MPC with Random Shooting)

**What will you implement:**

Action selection using your learned dynamics model and a given reward function.

**What code files to fill in:**

1. `sjtuRL2026/agents/model_based_agent.py`: the rest of the file, except for the CEM strategy in `get_action`.

**What command to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/obstacles_1_iter.yaml
```

Recall the overall flow of our training loop: we first collect data with our policy (which starts as random), we train our model on that collected data, we evaluate the resulting MPC policy (which now uses the trained model), and repeat. To verify that your MPC is indeed doing reasonable action selection, run one iteration of this process using the command above. This will evaluate your MPC policy, but not use it to collect data for future iterations. Look at `eval_return`, which **should be greater than -70** after one iteration.

#### Deliverables

Include this run in your PDF report and report your `eval_return`.

---

### Problem 3: On-Policy Data Collection and Iterative Training

**What will you implement:**

MBRL algorithm with on-policy data collection and iterative model training.

**What code files to fill in:**

None. You should already have done everything needed, because `run_hw4.py` already aggregates your collected data into a replay buffer. Iterative training means to just train on our growing replay buffer while collecting new data at each iteration using the most newly trained model.

**What commands to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/obstacles_multi_iter.yaml

python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/reacher_multi_iter.yaml

python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_multi_iter.yaml
```

You should expect rewards of around **-25 to -20** for the obstacles env, rewards of around **-300 to -250** for the reacher env, and rewards of around **250 to 350** for the cheetah env.

#### Deliverables

Include the return plots for these runs in your PDF report.

---

### Problem 4: Hyperparameter Ablation

**What will you implement:**

You will compare the performance of your MBRL algorithm as a function of three hyperparameters: the number of models in your ensemble, the number of random action sequences considered during each action selection, and the MPC planning horizon.

**What code files to fill in:**

None.

**What commands to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/reacher_ablation.yaml
```

Modify (or make copies of) the YAML file to ablate each of the hyperparameters. For each hyperparameter, do at least 1 run with it increased and 1 with it decreased from the default (so **7 runs total**). Make sure to keep the other hyperparameters the same when studying the effect of one of them.

Default values in `reacher_ablation.yaml`:
- `ensemble_size: 3`
- `mpc_num_action_sequences: 1000`
- `mpc_horizon: 10`

#### Deliverables

1. Include these runs and the corresponding results in your PDF report.
2. Include the following plots (as well as captions that describe your observed trends):
   - Effect of ensemble size
   - Effect of the number of candidate action sequences
   - Effect of planning horizon

Be sure to include titles and legends on all of your plots.

---

### Problem 5: Cross-Entropy Method (CEM)

**What will you implement:**

You will compare the performance of your MBRL algorithm with action selection performed by random-shooting (what you have done up to this point) and CEM.

Because CEM can be much slower than random-shooting, we will only run MBRL for 5 iterations for this problem. We will try two hyperparameter settings for CEM and compare their performance to random-shooting.

**What code files to fill in:**

1. `sjtuRL2026/agents/model_based_agent.py`: the CEM action selection strategy in `get_action`.

**What commands to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_cem.yaml
```

You should expect rewards around **800 or higher** when using CEM on the cheetah env. Try a `cem_num_iters` value of both **2 and 4**, and compare results.

#### Deliverables

1. Include these runs and the corresponding results in your PDF report.
2. Include a plot comparing random shooting (from Problem 3) with CEM, as well as captions that describe how CEM affects results for different numbers of sampling iterations (2 vs. 4).

---

### Problem 6: MBPO (Model-Based Policy Optimization)

**What will you implement:**

A variant of MBPO. Another way of leveraging the learned model is through generating additional samples to train the policy and value functions. Since RL often requires many environment interaction samples, which can be costly, we can use our learned model to generate additional samples to improve sample complexity. In MBPO, we build on your SAC implementation from HW3 and use the learned model for generating additional samples to train our SAC agent. We will try three settings:

- `mbpo_rollout_length: 0` -> model-free SAC baseline
- `mbpo_rollout_length: 1` -> Dyna-style
- `mbpo_rollout_length: 10` -> full MBPO

**What code files to fill in:**

1. `sjtuRL2026/scripts/run_hw4.py`: the `collect_mbpo_rollout` function at the top of the file.

**What commands to run:**

```
python sjtuRL2026/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_mbpo.yaml --sac_config_file experiments/sac/halfcheetah_clipq.yaml
```

Edit `experiments/sac/halfcheetah_clipq.yaml` to change the MBPO rollout length:
- `mbpo_rollout_length: 0` -> model-free SAC baseline
- `mbpo_rollout_length: 1` -> Dyna-style
- `mbpo_rollout_length: 10` -> full MBPO

You should be able to reach returns around **700 or higher** with full MBPO (rollout length of 10).

#### Deliverables

1. Include these 3 runs and the corresponding comparison in your PDF report.
2. Include a plot to show a comparison between the 3 runs, and explain any trends you see.

---

## Submission

Submit only **one PDF report** to **HW4** on the course submission portal. You do not need to upload code, TensorBoard logs, experiment logs, datasets, or a separate `submit.zip` file.

You may use `hw4_template.tex` as your report template. A simple workflow is to upload the `.tex` file to Overleaf, fill in your answers and figures, compile it on Overleaf, and submit the generated PDF. You do not need to submit the `.tex` source file.

The following snippet is only an example. Replace the filename and caption with your own experiment plot. After uploading a plot image to a `figures/` folder in the same Overleaf project, you can insert it with:

```tex
\begin{figure}[H]
    \centering
    \includegraphics[width=0.75\textwidth]{figures/reacher_return.png}
    \caption{Return curve for the Reacher experiment.}
    \label{fig:reacher-return}
\end{figure}
```

Your PDF report should be self-contained and include:

- answers to the analysis questions;
- the dynamics-model training loss curves;
- the MPC one-iteration `eval_return`;
- return plots for the iterative MBRL runs;
- ablation plots for ensemble size, candidate action sequences, and planning horizon;
- the random shooting vs. CEM comparison, including CEM iteration comparisons;
- the MBPO comparison for SAC-only, Dyna-style, and full MBPO;
- brief implementation notes describing the main changes and commands/configurations used.

The report should be clear enough for the teaching staff to understand and grade your results without inspecting your local code or log files.

---

*This Markdown file mirrors the LaTeX/PDF homework writeup; mathematical expressions keep LaTeX notation.*
