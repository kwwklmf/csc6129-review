# CSC6129 · Topics Included in the Final Exam

范围表 PDF pp. 3–6。下列 ID 和页码以老师的表为准。每行的最后一栏也是复习核对清单。

| ID | Week | PDF | Topic | 中文 | 要会做什么 |
|---|---|---|---|---|---|
| 7 | 3 | 4–17 | Finite MDPs, rewards and returns | 有限马尔可夫决策过程与回报 | 检查马尔可夫性，读转移表，计算条件奖励与折扣回报 |
| 8 | 3 | 19–32 | Value functions and Bellman equations | 价值函数与贝尔曼方程 | 写状态与动作价值，推期望式、最优式，提取最优策略 |
| 9 | 3 | 34–47 | Dynamic programming | 动态规划 | 区分评估、改进、策略迭代、价值迭代与广义策略迭代 |
| 10 | 4–5 | 6–14 | Monte Carlo prediction and control | 蒙特卡洛预测与控制 | 区分首次与每次访问、探索和重要性采样 |
| 11 | 4–5 | 16–22 | Temporal-difference prediction | 时序差分预测 | 写 TD 目标和误差，比较 MC 与 TD，辨认自举 |
| 12 | 4–5 | 24–37,43–44 | Tabular temporal-difference control | 表格型时序差分控制 | 计算 Sarsa、Q-learning、Expected Sarsa 和 Double Q 的目标 |
| 13 | 6 | 4–19 | Value approximation and gradient Monte Carlo | 价值逼近与梯度蒙特卡洛 | 从特征写预测，最小化加权价值误差，推导随机更新 |
| 14 | 6 | 21–33 | Semi-gradient methods and stability | 半梯度方法与稳定性 | 比较全梯度、半梯度和均值不动点，判断发散风险 |
| 16 | 7 | 4–22 | Policy parameterization and the policy gradient theorem | 策略参数化与策略梯度定理 | 推导 softmax 分数、轨迹梯度与状态访问权重 |
| 17 | 7 | 23–36 | REINFORCE and baselines | REINFORCE 与基线 | 写采样估计，处理折扣，证明基线消去并分析方差 |
| 19 | 8 | 4–16 | One-step actor–critic | 单步行动者与评论家 | 算两组更新和估计偏差，判断更新方向 |
| 21 | 8 | 30–36 | Proximal Policy Optimization (PPO) | 近端策略优化 | 固定旧策略和优势，计算比率，按正负推分段函数与导数 |
| 22 | 9 | 4–13 | Language generation as a policy | 把语言生成看作策略 | 将序列分解成 token，识别状态、动作与奖励 |
| 23 | 9 | 15–22 | RLHF and preference reward modeling | 人类反馈与偏好奖励建模 | 从排序提取偏好对，计算 Bradley–Terry 概率和梯度 |
| 24 | 9 | 23–33 | KL-regularized, PPO-based RLHF | 带 KL 正则的 PPO 式 RLHF | 分清模型角色，计算 token 级 KL 惩罚、回报和更新 |
| 25 | 10 | 4–14 | Direct Preference Optimization (DPO) | 直接偏好优化 | 推导最优策略、隐式奖励、偏好损失与梯度 |
| 28 | 11 | 4–13 | Verifiable rewards and group baselines | 可验证奖励与组内基线 | 计算组内优势，比较均值与留一法，说明零方差边界 |
| 29 | 11 | 15–22 | Group Relative Policy Optimization (GRPO) | 组相对策略优化 | 按回答与 token 两级平均，推导裁剪与 KL 估计 |
| 33 | 12 | 20–27,29–34 | On-policy distillation | 同策略蒸馏 | 区分前缀来源和教师信号，推导反向 KL，合并结果奖励 |
