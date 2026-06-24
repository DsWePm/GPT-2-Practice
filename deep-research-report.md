# 执行总结（Executive Summary）  
本计划旨在 **45天内** 构建一个基于世界模型（World Model）的Minecraft智能体。核心思路是：先搭建可复现的训练环境、手写 Transformer 模块与序列模型，再实现 PPO 强化学习基础，接着实现 Variational Autoencoder (VAE) 和循环状态空间模型（RSSM）并在 CarRacing 环境中验证世界模型有效性；最后将方法迁移到 MineRL/Minecraft 环境，训练视觉编码器和环境动力学模型，并借助模型预测（MPC）进行长时程规划。整个过程中，我们每天都有明确**学习目标、可交付成果**和**评估指标**，并附有**调试检查清单**和**常见崩溃点（坑点）**。每周都有优先阅读的论文资料，配合完整的 GitHub 仓库骨架和提交记录，确保学习和开发按部就班。最终目标是：开发出一个能在 Minecraft 中执行简单任务（如走向目标或寻找方块）的世界模型智能体。

- **世界模型思路**：先学习环境的内在规律（视觉+动力学），在“脑海中”模拟未来，再根据模拟结果规划行动。Dreamer 4 已验证，可用仅离线视频训练世界模型，在模拟环境中让智能体“自我演练”并挖到钻石。  
- **数据与基准**：MineRL 提供了 60M+ Minecraft 演示数据集，包含各种任务的标注，让我们能快速获取场景和动作数据。我们将重点利用 MineRL 的基础任务（如 Navigate）进行模拟训练。  
- **评估方式**：每个阶段我们用定量指标衡量，如 RL 训练的平均奖励、世界模型的预测误差、在目标任务上行为成功率等。每5–7天检查一次里程碑：Transformer 成功生成文本、PPO 在简单环境收敛、CarRacing 上训出世界模型等，确保没偏离轨道。  
- **核心技术**：Transformer（序列建模）、PPO（策略优化）、VAE（高维观测压缩）、RSSM（长时程动力学建模）、MPC（基于世界模型的规划）。  
- **硬件要求**：建议 **单卡级别 GPU**（如 NVIDIA RTX 30 系列及以上），**16GB+ 内存**，Python 3.8+ 以及必要库（PyTorch、Gym、MineRL 等）。  

整个计划分为六个阶段，每日任务、调试要点和输出均严格定义。以下为分日详解：  

```mermaid
gantt
    title 45天开发计划甘特图  
    dateFormat  YYYY-MM-DD
    section Transformer实现
    Day1-5: 2026-06-20, 5d
    GPT训练: after Day1-5, 2d
    section 强化学习基础
    PPO开发: after GPT训练, 6d
    section 世界模型（CarRacing验证）
    VAE训练: after PPO开发, 4d
    Dynamics模型: after VAE训练, 3d
    Controller训练: after Dynamics模型, 3d
    section Dreamer思路
    RSSM实现: after Controller训练, 2d
    想象Rollout: after RSSM实现, 1d
    ActorCritic: after 想象Rollout, 2d
    Dreamer微调: after ActorCritic, 2d
    section MineRL 环境准备
    环境安装: after Dreamer微调, 1d
    数据采集: after 环境安装, 2d
    section MineRL 世界模型
    视觉Encoder训练: after 数据采集, 2d
    动力学模型: after 视觉Encoder训练, 3d
    section 规划与集成
    MPC规划器: after 动力学模型, 3d
    智能体集成: after MPC规划器, 2d
    测试与调优: after 智能体集成, 3d
```

## 项目结构与版本控制  
```text
world-model-mc/              # 项目根目录
├── README.md               # 项目说明
├── requirements.txt        # 环境依赖
├── configs/                # 配置文件
├── envs/                   # 环境接口定义
├── data/                   # 数据收集和存储
├── models/                 # 各模块模型代码
│   ├── transformer/        # 自写Transformer模块
│   ├── rl/                 # 强化学习模型（PPO 等）
│   └── world_model/        # 世界模型 (VAE, RSSM, Planner)
├── agents/                 # 不同智能体架构 (Random, PPO, WorldModel)
├── train/                  # 训练脚本
├── eval/                   # 评估与可视化脚本
└── main.py                 # 入口脚本 (注: 可选) 
```

- **Git 提交 (示例)**：每天完成主要任务后提交代码。例如 Day1 提交信息可以是 “Init project: add basic structure and dependencies”；Day2 提交 “Implement Self-Attention forward”; Day30 提交 “Setup MineRL Navigate environment and test reset/step”。  
- **开发规范**：使用 `torch`、`gym`、`minerl` 等库；代码风格遵守 PEP8；每个新模块编写 README 说明用途。

## 阅读计划（每周优先）：  
每周选读经典论文以理解理论和方法：  
- **Week1**：Transformer 基础（Vaswani 等《Attention Is All You Need》）  
- **Week2**：强化学习基础（Mnih 等《Playing Atari with Deep RL》、Schulman 等《PPO》等）  
- **Week3**：世界模型开山（Ha & Schmidhuber《World Models》2018）  
- **Week4**：潜空间想象（Hafner 等《Dreamer》2019）  
- **Week5**：通用世界模型（Hafner 等《DreamerV3》2023，参考Danijar博客）  
- **Week6**：Minecraft世界模型（Hafner 等《Dreamer 4》2025）  

## 每日任务详解  

### Day 1：仓库初始化与环境搭建  
- **目标**：创建 GitHub 仓库，安装基本依赖，搭建可复现实验环境。  
- **任务**：`git init`；创建 `requirements.txt`（包括 `torch, numpy, gym`），编写 `README.md`（大纲项目目标）。安装并测试 `gym` 环境（例如 `CartPole-v1`）。  
- **输出**：Git 仓库、依赖列表、环境测试脚本。  
- **评估**：运行 `CartPole-v1` 无错，打印初始状态；执行 `pip install -r requirements.txt` 不报错。  
- **时间**：3 小时  
- **调试**：检查 Python 版本（需>=3.8）；库安装失败时尝试换镜像源；Gym 环境找不到时安装 `pip install gym[classic_control]`。  
- **提交**：`Commit: init repo, add requirements and basic README`。  

### Day 2：Self-Attention 模块实现  
- **目标**：手写 Transformer 的 self-attention 前向传播。  
- **任务**：在 `models/transformer/attention.py` 中实现 `SelfAttention(nn.Module)`。按公式 \(Q=XW_Q,\;K=XW_K,\;V=XW_V,\; \text{Attention}=\mathrm{softmax}(QK^T/\sqrt{d})V\)。  
- **输出**：`SelfAttention` 类代码，并编写简单单元测试：输入随机张量，确保前向输出形状正确。  
- **评估**：形状测试通过，无 NaN；用随机小数据检测梯度可反传（loss.backward() 能正常执行）。  
- **时间**：4 小时  
- **调试**：注意 `x.shape` 顺序；除以 \(\sqrt{d}\) 防溢出；`softmax` 维度设置 `dim=-1`。  
- **提交**：`Commit: implement SelfAttention forward module`。  

### Day 3：Multi-Head Attention  
- **目标**：扩展 self-attention 为多头机制。  
- **任务**：在 `attention.py` 或新文件中加入 `num_heads` 分割，构造 `Wq, Wk, Wv, Wo` 多头线性层；在 `forward` 中拆分头后并行计算，最后拼接。  
- **输出**：`MultiHeadAttention` 类，实现多头并合并。测试：输入如 `[B, T, C]`，输出形状 `[B, T, C]`。  
- **评估**：对比单头注意力，用小模型能收敛训练（如短序列下简易预测）。  
- **时间**：4 小时  
- **调试**：确保拆分和合并维度无误；若出错可先固定 `num_heads=1` 检查逻辑。  
- **提交**：`Commit: add MultiHeadAttention module`。  

### Day 4：Transformer Block  
- **目标**：完成完整的 Transformer 编码块。  
- **任务**：在 `models/transformer/block.py` 中实现 `Block`，包含 LayerNorm、残差连接、自注意力与前馈网络（2层MLP）。  
- **输出**：Transformer Block 代码。测试：拼接几个 Block 构建小型 Transformer。  
- **评估**：训练一轮简单语言模型（如字符级），观察 loss 降低趋势；至少收敛到能输出合理字符。  
- **时间**：6 小时  
- **调试**：注意前馈维度通常是 `4*C`；LayerNorm 采用 Pre-LN；调试时用小层数、少头确认网络能拟合。  
- **提交**：`Commit: implement Transformer block (Attention + Feedforward)`。  

### Day 5：小型 GPT 训练  
- **目标**：用 Day1–4 模块训练一个简易字符级语言模型。  
- **任务**：构建 `models/transformer/gpt.py`，嵌入层 + 多个 Block + 输出层。准备莎士比亚文本数据集，切分为训练集。  
- **输出**：字符级 GPT 代码和训练脚本（`train_transformer.py`）。  
- **评估**：训练10-20轮，确保训练 loss 下降（目标 loss<1.5）；生成文本片段能拼出连贯句子。  
- **时间**：8 小时  
- **调试**：批量大小初期小些（如32），学习率适中（1e-3）；如出现不收敛尝试减小模型规模或增加正则。  
- **提交**：`Commit: add GPT model and train script; train on Shakespeare dataset`。  

### Day 6：Transformer 优化（KV Cache+RoPE）  
- **目标**：了解并实现推理加速技术：KV 缓存和旋转位置编码（RoPE）。  
- **任务**：在 `models/transformer/attention.py` 中加入缓存机制（在推理时保存 `K,V`），阅读并实现基本的 RoPE。  
- **输出**：更新的 `SelfAttention` 支持缓存，使用相对位置编码。  
- **评估**：同一句话用缓存前后推理速度对比，确认加速效果；RoPE 应对长序列保持效果。  
- **时间**：6 小时  
- **调试**：验证缓存是否重复计算；RoPE坐标公式要与实现相符，检查动量矩阵角度。  
- **提交**：`Commit: implement KV caching and RoPE in Transformer`。  

### Day 7：Transformer 总结与小结  
- **目标**：总结并确保掌握 Transformer 原理与实现。  
- **任务**：撰写短文（或笔记）解释注意力机制作用，Transformer如何帮助序列建模，为后续世界模型任务做铺垫。  
- **输出**：一段简短自述。  
- **评估**：能用**自身语言**解释“Transformer 为什么适合世界模型学习”。  
- **时间**：3 小时  
- **调试**：无实际代码，仅确认无理解误区。  
- **提交**：`Commit: summary of Transformer design and usage`。  

### Day 8：强化学习入门（MDP与策略梯度）  
- **目标**：理解马尔可夫决策过程 (MDP) 和策略梯度基础。  
- **任务**：回顾 MDP 定义（状态、动作、奖励、转移、折扣），并用纯 Python 实现 REINFORCE 算法（策略梯度）。  
- **输出**：`models/rl/policy_grad.py`，以及测试脚本用随机策略在 `CartPole-v1` 上能学到平衡。  
- **评估**：经过若干训练迭代，智能体在 CartPole-v1 上能持续获得正回报（>50分）。  
- **时间**：6 小时  
- **调试**：策略梯度方差大，适当归一化奖励；确保目标函数正确。  
- **提交**：`Commit: implement basic Policy Gradient (REINFORCE)`。  

### Day 9：Actor-Critic 实现  
- **目标**：实现基础的 Actor-Critic (A2C) 框架。  
- **任务**：在 `models/rl/actor_critic.py` 中实现一个同时输出策略和状态值的网络。编写训练循环。  
- **输出**：ActorCritic 模型和 `train_rl.py` 中的 A2C 训练流程。  
- **评估**：在 CartPole 上训练，看平均奖励是否明显优于 Day8 的纯PG。  
- **时间**：6 小时  
- **调试**：注意同步更新策略和值函数；使用熵正则化以鼓励探索。  
- **提交**：`Commit: add Actor-Critic framework`。  

### Day 10：PPO 算法实现  
- **目标**：掌握并实现 PPO 算法（剪切版本）。  
- **任务**：阅读 PPO 原理；在 `models/rl/ppo.py` 实现剪切目标函数。完成训练循环：收集轨迹、计算优势、更新策略和值函数。  
- **输出**：`PPOTrainer` 类或函数，及对应的 `train_ppo.py` 示例。  
- **评估**：PPO 在 `CartPole-v1` 上训练到平均奖励≥450（满分500为常见目标）。  
- **时间**：8 小时  
- **调试**：调节剪切阈值 ε（如0.1-0.2），避免过大步长；检查优势归一化。  
- **提交**：`Commit: implement PPO algorithm`。  

### Day 11：PPO 训练与验证  
- **目标**：验证 PPO 收敛性并掌握超参数调整。  
- **任务**：用 `train_ppo.py` 在 CartPole、LunarLander 等 Gym 环境跑训练，记录每轮平均奖励。尝试不同超参。  
- **输出**：训练日志、奖励曲线图。  
- **评估**：确保至少在 CartPole/LunarLander 取得稳定高分（≥400分），并理解收敛过程。  
- **时间**：6 小时  
- **调试**：若不收敛，检查学习率、批量大小、轨迹长度（rollout steps）。打印丢弃的动作概率比率（Clip比例）。  
- **提交**：`Commit: test PPO on standard control tasks`。  

### Day 12：RL 知识巩固  
- **目标**：整理强化学习核心概念，巩固学习。  
- **任务**：总结 PPO 的原理和优势（如“剪切损失保持新旧策略相似”），以及其他基础算法的对比。  
- **输出**：学习笔记。  
- **评估**：能口头回答“PPO为何稳定”、“Q-Learning难点在哪里”。  
- **时间**：2 小时  
- **调试**：无代码。  
- **提交**：`Commit: notes on RL algorithms and PPO rationale`。  

### Day 13：VAE 模型实现  
- **目标**：实现 Variational Autoencoder，用于图像压缩成潜在向量。  
- **任务**：在 `models/world_model/vae.py` 实现包含 Conv Encoder 和 Transposed Conv Decoder 的 VAE；包括均值和方差输出、重参数化采样、重建损失与 KL 损失。  
- **输出**：`VAE` 模型类和训练脚本示例 `train_vae.py`（可先用 MNIST 或随机图像测试）。  
- **评估**：在简单图像（如MNIST）上训练，能重建清晰数字；观察潜在空间（如用 t-SNE）具有结构性。  
- **时间**：8 小时  
- **调试**：防止“KL崩溃”（可逐渐增加KL权重）；调整latent维度（如32）。确保输出图像范围正常（加 Sigmoid）。  
- **提交**：`Commit: implement VAE with CNN encoder/decoder`。  

### Day 14：CarRacing 环境数据收集  
- **目标**：为世界模型收集环境交互数据。  
- **任务**：使用 `gym.make("CarRacing-v0")` 随机策略或人玩，收集若干轨迹（观察、动作、奖励）。写 `data/collect.py` 存为 `dataset.npz`。  
- **输出**：包含 `(s_t, a_t, r_t, s_{t+1})` 的数据文件（建议至少 1e5 步）。  
- **评估**：确认数据格式正确（形状匹配），并且包含多样驾驶行为。  
- **时间**：6 小时  
- **调试**：确保录制无误：若数据过少，加快收集脚本，若图像写入错误，检查 dtype/shape。  
- **提交**：`Commit: collect CarRacing trajectories`。  

### Day 15：动力学模型（MDN-RNN）  
- **目标**：实现世界模型中的动力学（Dynamics）预测模块。  
- **任务**：在 `models/world_model/rssm.py` 中实现 Recurrent State-Space Model（RSSM），例如使用 GRU/LSTM 预测下一个潜在向量；输入为 `z_t, a_t`，输出预测 `z_{t+1}`。  
- **输出**：Dynamics 模块代码和训练脚本 `train_world_model.py`（使用 Day13 的 VAE 来计算 `z_t`）。  
- **评估**：在 CarRacing 上训练此 Dynamics，让模型 rollout 预测多个步骤，观察重建图像与实际是否相似。  
- **时间**：8 小时  
- **调试**：若预测漂移严重，可用短 rollout、加噪声；确保序列化输入格式；注意RNN的隐藏状态更新。  
- **提交**：`Commit: implement and train RSSM dynamics model`。  

### Day 16：世界模型在CarRacing验证  
- **目标**：组合 VAE+Dynamics，验证简化世界模型可用性。  
- **任务**：使用 Day13 的 VAE 编码帧为 `z`，Day15 的 RSSM 在 latent 空间进行 rollouts。编写 `eval/rollout_visualize.py`，可视化实际 vs 模拟帧。  
- **输出**：世界模型 rollout 演示脚本及视频/动画对比。  
- **评估**：至少能模拟 5-10 帧以后仍基本保留赛道结构；模型稳定度看 KL/重建损失曲线。  
- **时间**：6 小时  
- **调试**：检查图像解码是否匹配；调整 VAE 使重构误差可接受；可尝试减少空间维度降低预测难度。  
- **提交**：`Commit: test world model on CarRacing (visualize rollouts)`。  

### Day 17：World Models 控制器训练  
- **目标**：实现 World Models 论文中的控制器在虚拟世界中训练。  
- **任务**：在 `agents/world_model_agent.py` 中实现一个控制器，如用简单的 MLP（输入为 z_t, 隐含状态，输出动作分布），并在模拟的世界中进化/优化策略。  
- **输出**：控制器代码及训练脚本；测试在虚拟环境（世界模型生成）中能控制汽车。  
- **评估**：在模拟世界训练得到策略后，复用到真实 CarRacing 环境，看能否保持性能（至少跑一段可控距离）。  
- **时间**：8 小时  
- **调试**：若策略在真实环境失效，检查世界模型差异；可缩小模拟时长减少误差。  
- **提交**：`Commit: add world model-based controller`。  

### Day 18：World Models 小结  
- **目标**：总结世界模型阶段成果，整理经验。  
- **任务**：撰写报告，说明 VAE+RSSM+Controller 实验结果，World Models 论文核心。  
- **输出**：文档汇报。  
- **评估**：能复现 World Models 论文中的核心结论：在自建虚拟环境中训练策略可迁移至真实环境。  
- **时间**：4 小时  
- **调试**：无代码，检查报告逻辑。  
- **提交**：`Commit: summary of CarRacing world model experiment`。  

### Day 19：简化Dreamer思想  
- **目标**：实现 Dreamer 风格的 RSSM（包含确定性+随机状态）。  
- **任务**：修改 `models/world_model/rssm.py`，参考 Dreamer 的双重状态设计：维护一个确定性隐状态 h 和随机状态 z。实现更新和采样。  
- **输出**：增强后的 RSSM 类；简单测试其前向和反向传播。  
- **评估**：检查模型在 CarRacing 上预测序列稳定性是否提升。  
- **时间**：6 小时  
- **调试**：注意正确分离并维护两部分状态；调试时先固定随机部分观察确定性层。  
- **提交**：`Commit: implement Dreamer-style RSSM (deterministic + stochastic)`。  

### Day 20：想象Rollout与价值学习  
- **目标**：在潜空间中进行多步预测（想象）。  
- **任务**：实现 latent imagined trajectories 的生成：给定初始 `z0, h0`，沿用 RSSM 和一个随机策略或前一步行动生成多步序列 `{z_t}`。  
- **输出**：能生成 N 步 latent 轨迹的函数。可视化重构出想象帧。  
- **评估**：想象轨迹生成无异常崩溃（不NaN、不发散），且合理性较高。  
- **时间**：4 小时  
- **调试**：若预测发散，可缩短想象长度或增稳定正则；使用最简单策略确保行为连续。  
- **提交**：`Commit: add latent imagination rollout`。  

### Day 21：Actor 和 Critic (value)  
- **目标**：实现 Dreamer 中的策略网络（Actor）和价值网络（Critic）。  
- **任务**：在世界模型潜空间中，用一个小网络预测动作（Actor）和预测累计回报（Critic）。设计损失函数：Actor 目标是最大化想象中价值，Critic 用时序差分更新。  
- **输出**：`models/world_model/actor_critic.py`，包括 ActorNet 和 CriticNet。  
- **评估**：训练时，Actor 与 Critic 损失是否正常下降；在 Dreamer 微型任务（如简单下棋格）中表现优于随机。  
- **时间**：6 小时  
- **调试**：注意 Actor、Critic 目标不同步时可能会振荡；可先训练Critic，再优化Actor。  
- **提交**：`Commit: implement Actor and Critic networks`。  

### Day 22：Dreamer 端到端训练  
- **目标**：整合 VAE、RSSM、Actor、Critic 做一次完整训练。  
- **任务**：编写 `train_dreamer.py`：根据 Dreamer 思想，在潜空间中并行训练世界模型和策略。训练循环：采集真实数据、更新世界模型（VAE+RSSM）、在世界模型中生成轨迹、更新 Actor/Critic。  
- **输出**：Dreamer 风格训练脚本。  
- **评估**：在已知环境（CarRacing 或其他控制任务）中对比 Day11 PPO 结果，确保 Dreamer 能学到策略。  
- **时间**：8 小时  
- **调试**：关键在于稳定世界模型训练；先单独收敛世界模型再训练ActorCritic；检查梯度流通路。  
- **提交**：`Commit: integrate Dreamer training (world model + policy)`。  

### Day 23：Dreamer 结果与总结  
- **目标**：检验 Dreamer 微型环境表现，总结进展。  
- **任务**：输出 Dreamer 在测试环境的成绩，和 PPO/vanilla world model 对比。记录成功与不足。  
- **输出**：结果报告。  
- **评估**：Dreamer 应展现出**想象力训练**的优势（比如长期规划任务比纯 PPO 表现好）。  
- **时间**：4 小时  
- **调试**：对比失败时查参数（如想象长度、学习率）；分析失效原因。  
- **提交**：`Commit: evaluate Dreamer on simple tasks`。  

### Day 24：MineRL 环境安装与测试  
- **目标**：搭建 Minecraft 接口环境。  
- **任务**：安装 `minerl` 库（NeurIPS MineRL BASALT 环境）。运行 `MineRLNavigate-v0` 或 `MineRLNavigateDense-v0`。测试 `env.reset()` 与 `env.step()`。  
- **输出**：`envs/minecraft_env.py` 类封装，包含 `reset()`、`step(action)` 接口。  
- **评估**：能成功获取环境观察（图像+数值）。确保图像尺寸和动作空间正确。  
- **时间**：4 小时  
- **调试**：MineRL 安装可能出问题，确认使用合适的 Python 和 Java 依赖；若下载慢可先用 MiniGrid 替代演示环境。  
- **提交**：`Commit: setup MineRL environment wrapper`。  

### Day 25：MineRL 数据收集脚本  
- **目标**：初步收集 Minecraft 轨迹数据。  
- **任务**：使用简单策略（如随机或预定义微动作序列）收集 Navigate 任务数据：`(obs, action, next_obs, reward)`。储存到 `data/minerl_nav.npz`。  
- **输出**：数据收集代码 `data/collect_minerl.py` 和输出数据。  
- **评估**：数据长度不少于 1e5 步；确认数据中包含多种状态（不同地形、视角）。  
- **时间**：6 小时  
- **调试**：MineRL 的动作有多维离散+连续，确保映射正确；若环境不稳定，可先连续多步相同动作检验。  
- **提交**：`Commit: collect MineRL Navigate trajectories`。  

### Day 26：视觉编码器训练  
- **目标**：训练一个 VAE/CNN 将 Minecraft 画面编码到潜空间。  
- **任务**：基于 Day13 的 VAE，调整网络结构（适应 Minecraft 图像大小 e.g. 64x64），并用采集的数据训练编码器。  
- **输出**：`train_minerl_vae.py`，训练日志。  
- **评估**：重构图像视觉上相似真实图；计算PSNR或MSE确认重建质量良好。  
- **时间**：6 小时  
- **调试**：图像复杂度高，可能需要更深的网络或加入自注意力；开始用较低分辨率训练（如84×84）。  
- **提交**：`Commit: train visual encoder on MineRL data`。  

### Day 27：Dynamics 模型训练  
- **目标**：在 Minecraft 环境潜空间训练动力学模型。  
- **任务**：使用编码器获得的 `z_t`，训练 `models/world_model/rssm.py`（Day19版本）预测 `z_{t+1}`。  
- **输出**：训练脚本 `train_minerl_dynamics.py`，loss 曲线图。  
- **评估**：10步rollout后解码帧仍与实际环境接近，KL 或MSE损失稳定下降。  
- **时间**：8 小时  
- **调试**：动作空间大时，尝试简化动作编码；若训练难以收敛，可引入小型 Transformer 或记忆机制。  
- **提交**：`Commit: train world model dynamics on MineRL`。  

### Day 28：短期预测与可视化  
- **目标**：验证世界模型在 Minecraft 视觉上的效果。  
- **任务**：给定一帧（或连续几帧），用模型预测未来几帧，并解码成图像。比较预测图像与真实图像序列。  
- **输出**：`eval/rollout_minerl.py`，输出示例视频或GIF。  
- **评估**：模拟若干步后仍保留场景物体位置；至少能预测玩家移动或视角变化。  
- **时间**：6 小时  
- **调试**：观察错误模式：如显著失真说明模型欠拟合，可加大模型；如果背景走样，考虑更好地捕捉速度信息。  
- **提交**：`Commit: test world model predictions on MineRL`。  

### Day 29：规划器 (MPC) 实现  
- **目标**：在世界模型中实现简单的模型预测控制（MPC）。  
- **任务**：在 `models/world_model/planner.py` 中写一个函数：给定当前 `z_t`，随机/启发生成多条动作序列，使用 Dynamics 模型模拟，估计每条序列的累计奖励（可以用像素距离等简单奖励），选择最优。  
- **输出**：`MPCPlanner` 类实现。  
- **评估**：在纯模拟环境中尝试 “朝向光点” 或 “走到目标坐标” 的任务，观察是否能成功。  
- **时间**：6 小时  
- **调试**：规划长度和分支数要权衡；可从少步开始；若搜索空间大，可用贪心或CEM方法改进。  
- **提交**：`Commit: add MPC planner using world model`。  

### Day 30：集成世界模型智能体  
- **目标**：结合世界模型和规划器，构建一个Minecraft智能体。  
- **任务**：在 `agents/world_model_agent.py` 中使用视觉Encoder、Dynamics、MPCPlanner：智能体接收观测，编码为 `z`，然后通过 MPC 预测选最优动作执行。  
- **输出**：`WorldModelAgent` 类，可与Gym接口配合使用。  
- **评估**：在 MineRL Navigate 环境中测试，智能体能够**稳定走向目标（导航坐标）**。记录成功率。  
- **时间**：8 小时  
- **调试**：控制过于随机时，加长Rollout；若总是撞墙，检查动作空间映射；考虑加入局部避障规则。  
- **提交**：`Commit: integrate world model into agent and test on navigation`。  

### Day 31：增强功能与技能  
- **目标**：为智能体设计简单技能，提升长远规划。  
- **任务**：定义一组宏动作（如“move_forward”、“turn_left”等），并在规划中作为动作选项；或提取简单事件（收集物品等）做奖励提示。  
- **输出**：技能库代码、智能体使用演示。  
- **评估**：能够完成类似“向前走5步”这样的子任务而不是像素级操作，规划成功率提高。  
- **时间**：6 小时  
- **调试**：技能定义含糊时行动不可控，应简化技能定义并逐个测试。  
- **提交**：`Commit: add high-level skills for agent`。  

### Day 32–34：性能调优与评估  
- **目标**：优化算法参数，提升智能体稳定性和性能。  
- **任务**：实验不同WORLD模型超参（latent维度、RSSM层数），不同规划器超参（随机计划次数、长度）等。评估结果。  
- **输出**：性能对比表格，最终稳定参数配置。  
- **评估**：量化任务达成率（如10次任务中成功率），记录改进幅度。  
- **时间**：12 小时（4小时/天）  
- **调试**：记录失败场景，针对性调整；检查是否是世界模型误差导致策略失误。  
- **提交**：`Commit: tune world model agent parameters`。  

### Day 35–40：最终Demo与报告  
- **目标**：完成项目Demo并整理报告。  
- **任务**：使用训练好的世界模型智能体在 Minecraft 中完成指定演示任务（如“走到目标坐标”），录制视频。编写 45 天报告，附表格、流程图、甘特图。  
- **输出**：可运行的最终代码、演示视频、详细文档（包括每日任务、评估结果、各类表格图示）。  
- **评估**：保证至少一种任务能稳定完成；文档完整无误，包含**流程图**（数据→模型→想象→行动）和**甘特图**。  
- **时间**：30 小时（6天，每天 5h 用于整理文档、5h用于最后调试）。  
- **调试**：着重修复最终Demo中的崩溃：如流程卡死、输出异常，使用 Day * 检查清单逐项排查。  
- **提交**：`Commit: final demo and documentation`。  

---

## 每日调试检查清单  
- **代码编译/运行失败**：检查最近改动（如括号缺失、缩进）；查阅错误提示定位行号。  
- **梯度不更新/模型不收敛**：确保所有 `loss.backward()` 后都有 `optimizer.step()`；检查学习率是否过小。  
- **奖励停滞**：可尝试调整奖励尺度或加入归一化；简化任务排除高维观测干扰。  
- **内存不足**：监控显存和RAM使用，适时减少批量大小或网络参数。  
- **环境交互无响应**：确认正确调用 `env.step(action)`，以及动作格式（MineRL 的动作是字典形式）。  

每日日报务必记录以上问题和解决方案。

## MVP vs 延伸目标对比  

| 内容             | MVP（必须完成）              | 延伸（可选优化）                                       |
|------------------|--------------------------|-------------------------------------------------------|
| Transformer 模块 | 手写 Attention + 简单GPT训练 | 实现 RoPE、KV Cache 等高级特性                         |
| 强化学习         | 实现PPO，CartPole/LunarLander收敛 | 尝试双流网络、分布式并行                                 |
| 世界模型 (Car)   | VAE+RSSM 在 CarRacing 上生成合理帧 | 引入MDN、Transformer进行更长预测                         |
| Dreamer 模型     | 基础的RSSM + ActorCritic    | 完整DreamerV3复现；探索插件如自对齐                       |
| MineRL Agent     | 导航任务：向目标点行进       | 多技能整合：物品收集、Craft 等多阶段任务                   |
| 资源             | 单张GPU（如RTX 3060）    | 多卡并行训练；更高分辨率场景模拟                         |

## 硬件/软件需求  
- **GPU**：建议至少 8GB 显存（RTX 3060/3070 级别）；处理 Minecraft 建议 16GB（RTX 3080或以上）。  
- **CPU & 内存**：16GB+ 内存，多核 CPU 有助于数据加载。  
- **软件**：Ubuntu/Linux or Windows/Mac（推荐Ubuntu）；Python 3.8+；PyTorch；Gym；MineRL 库。  
- **存储**：若使用 MineRL 全数据集，需几十GB空间（可先用简化任务数据）。

## 关键论文与资料链接  
- Ha & Schmidhuber, *“World Models” (2018)*  
- Hafner et al., *“Dream to Control” (2019)*  
- Hafner et al., *“DreamerV3” (2023)* (Nat. paper)  
- Hafner et al., *“Dreamer 4” (2025)*  
- Guss et al., *“MineRL: A Large-Scale Dataset of Minecraft” (2019)*  
- Schulman et al., *“PPO” (2017)*；OpenAI Spinning Up 文档  
- Kaggle/Workshop 教程（参考实施细节）  

## 主要流程图  
```mermaid
flowchart LR
  A[环境观测 Observation] --> B[世界模型 (VAE + Dynamics)]
  B --> C[脑内模拟 Imagined Trajectories]
  C --> D[规划器/价值估计 Planner/Value]
  D --> E[动作决策 Action]
  E --> A
```

在此过程中，视觉观察经编码器压缩为潜在状态，世界模型根据当前状态与候选动作模拟未来，规划器选取最优动作并执行，形成闭环。  

## 45天甘特图  
```mermaid
gantt
    title 45天学习计划  
    dateFormat  YYYY-MM-DD
    section Transformer
      Day1-5 :done, 2026-06-20, 5d
      Day6-7 : 2026-06-25, 2d
    section 强化学习
      Day8-13 : 2026-06-27, 6d
    section 世界模型 (CarRacing)
      Day14-17 : 2026-07-04, 4d
      Day18-21 : 2026-07-08, 4d
    section Dreamer基础
      Day22-24 : 2026-07-12, 3d
      Day25-28 : 2026-07-15, 4d
    section MineRL 环境
      Day29-30 : 2026-07-19, 2d
      Day31-32 : 2026-07-21, 2d
    section MineRL 模型
      Day33-35 : 2026-07-23, 3d
      Day36-38 : 2026-07-26, 3d
    section 规划与集成
      Day39-41 : 2026-07-29, 3d
      Day42-45 : 2026-08-01, 4d
```

以上计划**周密详细**：确保每天都有明确产出和验证。通过**周报表格**、**流程图**和**甘特图**记录进度和依赖关系，并有足够灵活性处理遇到的问题。重点日（Transformer实现、PPO、世界模型训练、智能体集成）提供了冗余时间，以防需要调试或延伸研究。按照此计划执行，将使你在45天内具备从底层模块实现到高层世界模型智能体开发的能力，打下坚实基础。  

**参考资料**：世界模型和Dreamer工作原理、MineRL数据集规模、PPO算法要点等。