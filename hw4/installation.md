# HW4 环境与运行说明

本作业沿用 Gym 0.25.2、MuJoCo 2.2.0 和 PyTorch 1.13.1 的代码接口。不要直接把整个环境升级成 Gymnasium 后再运行原代码。

## 本地或云服务器

如已有完成 HW3 的环境，可先复用该环境，并在本次 HW4 根目录执行 `pip install -e .`。需要新环境时，建议使用 Linux 和 Python 3.10：

```bash
conda create -n sjtu-rl-hw4 python=3.10 -y
conda activate sjtu-rl-hw4
pip install -r requirements.txt
pip install -e .
```

也可使用 Colab 或自行租用 AutoDL 等云服务器。本课程没有提供 Google Cloud project、课程结算账号或免费额度，无需按旧版课程说明申请 Google Cloud。

Colab 运行时的 Python、预装软件和可用硬件可能与本作业不同；如果安装指定的旧版依赖失败，请改用可自行建立 Python 3.10 环境的本地电脑或云服务器，不要不断升级依赖来绕过报错。使用任何收费服务前自行确认费用，并及时保存结果、停止闲置实例。

在无显示器的 Linux 服务器上，渲染若提示缺少显示环境，可先设置：

```bash
export MUJOCO_GL=egl
```

## 开始实验前

1. 在 HW4 根目录执行命令，确认 `experiments/` 和 `sjtuRL2026/` 均存在。
2. 完成题目列出的代码 TODO。未填写的框架本来就不能直接训练。
3. 第 6 题需要把**自己在 HW3 中完成的** SAC 实现复制到 `sjtuRL2026/agents/soft_actor_critic.py`；当前文件只是明确提示这一前置条件的占位文件。不要寻找或提交教师答案目录。
4. 先执行 `python sjtuRL2026/scripts/run_hw4.py --help` 检查入口，再按题面逐项运行。CPU 可加 `--no_gpu`；MPC 批量预测和多项实验用 GPU 通常更合适。
5. 保存实验配置、随机种子、曲线和必要结果，在报告中说明。运行日志留作自己分析，不上传为作业附件。

## 提交

只提交一份编译成功、可以正常打开的 PDF 报告。可使用提供的 TeX 模板，不强制指定编译器，也不强制使用 Overleaf。代码、数据、模型、日志和 TeX 源文件均不需要提交。截止时间为北京时间 **2026 年 12 月 4 日 23:59**。
