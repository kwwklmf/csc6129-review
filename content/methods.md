# CSC6129 · 方法与公式对照

先看**改谁**。$V(s)$ 给状态打分，$Q(s,a)$ 给动作打分，$w$ 是预测分数的共享参数，$\theta$ 决定动作概率。再看**用什么来改**。同一行更新里，换一个目标或乘数，往往就换了方法。

## 01 · 都改同一个 Q，下一步查什么
<!-- targets | 10,12 | Sarsa 与 Q-learning -->

你在 A 右转拿到 1 分，到 B 后选右，最后拿到 0 分。**在 B 右转实际拿了 0 分，旧表却预测能拿 1 分。** MC 等到结束用实际的 0，Sarsa 在选中右转时就能查出估值 1。

记本次记录为 $(s,a,r,s',a')$，末尾的 $a'$ 是在下一状态实际选中的动作。本步奖励是 $r$，折扣是 $\gamma$，步长是 $\alpha$。更新的是**第一步**的 $Q(s,a)$。下面五行只换 $F$，它表示从 $s'$ 开始还值多少。伪代码用 `s2, a2` 表示下一状态和下一动作。

$$Y=r+\gamma F,\quad \delta=Y-Q(s,a)$$

$$Q^+(s,a)=Q(s,a)+\alpha\delta$$

| 方法 | 填进 $F$ 的公式 | 实现时看哪一步 |
|---|---|---|
| **Monte Carlo (MC)**<br>蒙特卡洛动作价值 | $F=G_{t+1}$，所以 $Y=G_t$<br>`F = G[t+1]` | **等走完。** 从记录倒算后来实际拿到的回报。 |
| **Sarsa**<br>同策略时序差分 | $F=Q(s',a')$<br>`F = Q[s2, a2]` | **查一个。** State–Action–Reward–State–Action，最后一个 A 是已抽到的动作。查它的估值，接着执行它。 |
| **Expected Sarsa**<br>期望 Sarsa | $F=\sum_u\pi(u\mid s')Q(s',u)$<br>`F = dot(pi[s2], Q[s2])` | **加权平均。** 指定策略的概率向量与下一行 Q 做点积。已经观测到的 $r,s'$ 不再平均。 |
| **Q-learning**<br>贪心目标 | $F=\max_u Q(s',u)$<br>`F = max(Q[s2])` | **取最大分数。** 即使探索时选了较差动作，目标仍用最高分。 |
| **Double Q-learning**<br>双表，更新 $Q_1$ | $u^*\in\arg\max_u Q_1(s',u)$<br>$F=Q_2(s',u^*)$<br>`i = argmax(Q1[s2])`<br>`F = Q2[s2, i]` | **先选后查。** 用表 1 拿动作下标，再去表 2 查同一动作。旧值和写回都用表 1。更新表 2 时互换角色。 |

**写回同一格。** `Q[s,a] += alpha * (Y - Q[s,a])`。双表这一行把两个 `Q` 都换成 `Q1`。如果 $s'$ 已经终止，五行都取 $F=0$，保留刚收到的 $r$。如果 $\pi$ 只选最大值动作，Expected Sarsa 和 Q-learning 的目标相同。**数值相同也要看怎么得到它。**

### 同一条记录，五种算法各算一次

A 右转的旧值为 2，$\gamma=\alpha=0.5$。在 B 按左、右的顺序，实际终局奖励为 $(4,0)$，$Q_1=(5,1)$，$Q_2=(2,6)$。前四行更新同一张表 $Q_1$，最后一行还会查 $Q_2$。默认在 B 左右各半，这次选右。各行独立从 2 出发。

<!-- demo -->

| 方法 | B 处取值 $F$ | 目标 $Y$ | 新值 $Q^+$ |
|---|---|---|---|
| MC | 右转实得 0 | 1 | 1.5 |
| Sarsa | 右转估值 1 | 1.5 | 1.75 |
| Expected Sarsa | 0.5 × 5 + 0.5 × 1 = 3 | 2.5 | 2.25 |
| Q-learning | max(5, 1) = 5 | 3.5 | 2.75 |
| Double Q | 表 1 选左，表 2 查左得 2 | 2 | 2 |

**手算 Sarsa。** 默认在 B 抽到右，左右概率各半。$Y=1+0.5(1)=1.5$，$\delta=1.5-2=-0.5$，$Q^+=2+0.5(-0.5)=1.75$。问 target 写 1.5，问 TD error 写 −0.5，问 updated value 写 1.75。

**作业里的同一问法。** [A1.2(d)](exercises.html#a1-2-d) 里 $r=0,\gamma=1$，旧值和步长是 $1/4,1/2$，下一状态的 Continue、Quit 估值为 $1/2,0$，各占一半，实际抽到 Quit。Sarsa、Expected Sarsa、Q-learning 的目标依次为 $0,1/4,1/2$，更新后依次是 $1/8,1/4,3/8$。再练 [双表反向排名 S26](exercises.html#s26)。

## 02 · 已知环境，什么时候平均，什么时候取最大
<!-- dp | 7,8,9 | 策略迭代与价值迭代 -->

Dynamic Programming（DP，动态规划）有环境概率 $p(s',r\mid s,a)$。先固定一个动作，算它在所有可能结果上的平均分。后面每行都用这个数。

$$B_V(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+\gamma V(s')]$$

| 方法 | 核心公式或循环 | 实现时看哪一步 |
|---|---|---|
| **Policy Evaluation**<br>策略评估 | $V^+(s)=\sum_a\pi(a\mid s)B_V(s,a)$<br>`V_new[s] = dot(pi[s], B[s])` | **固定策略，改 V。** 按策略平均动作。精确评估就解 $v_\pi=T_\pi v_\pi$，这里 $T_\pi$ 表示这次平均。 |
| **Policy Improvement**<br>策略改进 | $\pi^+(s)\in\arg\max_a B_{v_\pi}(s,a)$<br>`pi_new[s] = argmax(B[s])` | **固定价值，改动作。** 输出动作名。若已给 $q_\pi$，直接逐行取 argmax。 |
| **Policy Iteration (PI)**<br>策略迭代 | $v_k=v_{\pi_k}$<br>$\pi_{k+1}(s)\in\arg\max_a B_{v_k}(s,a)$<br>`V = evaluate(pi)`<br>`pi = improve(V)` | **完整评估后再改策略。** 标准 PI 内层解方程或反复评估，外层直到策略稳定。并列按题目的规则处理。 |
| **Value Iteration (VI)**<br>价值迭代 | $V_{k+1}(s)=\max_a B_{V_k}(s,a)$<br>`V_new[s] = max(B[s])` | **每轮就取最大分数写入 V。** 省去完整评估。求策略时再用题目指定的那一轮价值选动作。 |
| **Generalized Policy Iteration (GPI)**<br>广义策略迭代 | $V\to v_\pi$ 与 $\pi\to\mathrm{Greedy}(V)$ 交替推进 | 评估与改进相互影响的框架。允许评估尚未完成就改进，没有额外一条固定更新式。 |

**四条 Bellman 方程怎样还原。** 先看当前动作是否已指定。$v$ 需要先决定当前动作，$q$ 的当前动作已经给定。再看未来是照 $\pi$ 走还是最优地走。

$$v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a),\quad q_\pi(s,a)=B_{v_\pi}(s,a)$$

$$v_*(s)=\max_a q_*(s,a),\quad q_*(s,a)=B_{v_*}(s,a)$$

因此 $q_*$ 右侧的最大值在对 $s'$ 的求和**里面**。下一动作可以等看见落点再选。$v_*$ 的最大值在求和**外面**，因为现在就要选当前动作。

**手算排错。** [样卷 Q2](sample-final.html#q2) 中，先给 Continue 算平均奖励 $8/2+0/2=4$，再与 Quit 的 1 比较。同步 VI 只能读取旧表。从全零开始，两轮是 $(1,4)$、$(2,4)$。第一轮就写 $(2,4)$ 说明读了刚更新的值。对照 [A1.1 的 PI](exercises.html#a1-1)。

## 03 · 预测状态价值，完整回报和一步目标怎么选
<!-- prediction | 7,10,11 | MC、TD 与重要性采样 -->

$r=R_{t+1}$ 是刚收到的奖励。$G_t=r+\gamma G_{t+1}$ 是从当前动作开始的折扣回报，终点 $G_T=0$。表格预测先写 $V^+(s)=V(s)+\alpha[Y-V(s)]$，再选 $Y$。

| 方法 | 核心公式 | 实现时看哪一步 |
|---|---|---|
| **First-visit MC**<br>首次访问 | $Y=G_t$，只取 $t=\min\{k:S_k=s\}$<br>`if t == first[s]: update(G[t])` | 每局每状态只记最早一次。倒着算回报，仍按正向时间找第一次。 |
| **Every-visit MC**<br>每次访问 | $Y=G_t$，每个 $S_t=s$ 都计入<br>`update(G[t])` | 同一局重复到达同一状态，记多份回报。要做样本平均，第 $n$ 份取 $\alpha=1/n$。 |
| **TD(0)**<br>一步时序差分 | $Y=r+\gamma V(s')$<br>$\delta=Y-V(s)$<br>`Y = r + gamma * V[s2]` | **到下一状态就能改。** 用已有估值代替剩余回报，叫自举。终点 $V(s')=0$。 |
| **On-policy MC Control**<br>同策略 MC 控制 | $Q^+=Q+(G_t-Q)/N(s,a)$<br>$\pi^+\gets\epsilon\text{-greedy}(Q^+)$<br>`update_Q(G[t])`<br>`improve(Q, epsilon)` | 把访问单位换成 $(s,a)$。更新动作价值，再调整采样策略。$N$ 包含本次样本。 |
| **Ordinary Importance Sampling**<br>普通重要性采样 | $\rho_i=\prod_{k=t}^{T_i-1}\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}$<br>$\hat V=\frac1n\sum_i\rho_iG_t^{(i)}$<br>`mean(weights * returns)` | **用行为策略 $b$ 的记录估计目标策略 $\pi$。** 固定起点估 $v_\pi$，概率比一路相乘，分母用记录数 $n$。 |

**同一局里再到 A。** 设 $\gamma=1$，$A\xrightarrow{1}B\xrightarrow{2}A\xrightarrow{3}\bot$。从两次 A 出发的实际回报是 6 和 3。只看这一局，首次访问得 6，每次访问平均得 4.5。若旧 $V(B)=1$，第一次从 A 出发的 TD 目标已经能算出 $1+1=2$。见 [S25](exercises.html#s25)。

**三个容易漏的条件。** 若有 $m$ 个动作且贪心动作唯一，均匀探索时它的概率是 $1-\epsilon+\epsilon/m$，其他各为 $\epsilon/m$。离策略评估要求目标允许的动作在行为策略下也有正概率。若估的是 $q_\pi(s,a)$ 且首动作已指定，连乘从 $t+1$ 开始。

**[A1.2](exercises.html#a1-2) 看谁在抽样。** 完成链的概率为 $q=p^H$，目标策略总继续，完成后以概率 $\theta$ 得 1。普通 IS 单样本以概率 $q\theta$ 取 $1/q$，否则取 0。$n$ 条独立样本的 MSE 为 $(\theta/q-\theta^2)/n$。直接平均行为回报的 MSE 为 $q\theta(1-q\theta)/n+(1-q)^2\theta^2$。第一项随样本数缩小，偏差平方留下来。

## 04 · 把表格换成参数，目标要不要一起求导
<!-- approx | 13,14 | Gradient MC 与半梯度 -->

用同一组 $w$ 预测很多状态的价值。简记 $v=\hat v(s,w)$，$v'=\hat v(s',w)$，$x=x(s)$，$x'=x(s')$。在线性模型里 $v=w^\top x$，$\nabla_w v=x$，伪代码中的 `x2` 就是下一状态的特征向量。**统一写成 $w^+=w+\alpha h$，只比较 $h$。**

| 方法 | 加到权重上的方向 $h$ | 实现时看哪一步 |
|---|---|---|
| **Gradient Monte Carlo**<br>梯度 MC | $(G_t-v)\nabla_w v$<br>`h = (G[t] - v) * x` | 回合结束，用真实采样回报当固定标签。线性时为 $(G_t-v)x$。 |
| **Semi-gradient TD(0)**<br>半梯度 TD | $\delta\nabla_w v$<br>$\delta=r+\gamma v'-v$<br>`h = delta * x` | 用当前 $w$ 算 $v'$，这次求导时固定整个目标。线性时为 $\delta x$。 |
| **Residual Gradient**<br>样本残差全梯度 | $\delta(\nabla_w v-\gamma\nabla_w v')$<br>`h = delta * (x - gamma*x2)` | 对 $\delta^2/2$ 完整求负梯度。线性时多出 $-\gamma x'$，即 $\delta(x-\gamma x')$。 |
| **Semi-gradient Sarsa**<br>半梯度 Sarsa | $(r+\gamma\hat q(s',a',w)-q)\nabla_w q$ | $q=\hat q(s,a,w)$。下一动作仍用抽到的 $a'$。只对当前预测求导。 |
| **Approximate Q-learning**<br>近似 Q 学习 | $(r+\gamma\max_u\hat q(s',u,w)-q)\nabla_w q$ | 与上一行只差下一动作怎么取。最大化后的目标在本次更新中固定。 |

**[A1.3](exercises.html#a1-3) 为什么有三个不同答案。** $A\xrightarrow{0}B\xrightarrow{1}\bot$，$\gamma=1$，特征为 1 和 2，两状态等权，终点特征为 0。于是 $v_A=w,v_B=2w$，两处真实回报都是 1。

| 方法 | 在 A 的方向 | 在 B 的方向 | 平均方向为零 |
|---|---|---|---|
| Gradient MC | $1-w$ | $2(1-2w)$ | $(3-5w)/2=0\Rightarrow w=3/5$ |
| Semi-gradient TD | $(2w-w)\times1=w$ | $2(1-2w)$ | $(2-3w)/2=0\Rightarrow w=2/3$ |
| Residual Gradient | $(2w-w)(1-2)=-w$ | $2(1-2w)$ | $(2-5w)/2=0\Rightarrow w=2/5$ |

**代码里找 `detach()`。** 令 `target = r + gamma * V(s2)`。半梯度用 `0.5 * (target.detach() - V(s)).square()`，全梯度用 `0.5 * (target - V(s)).square()`。两式前向数值相同。`detach()` 让梯度在目标处停下。

**只盯 A 这一格。** 令 $w=1$，三种方向刚好是 $0,+1,-1$。半梯度和全梯度算出了同一个 $\delta=1$，差在乘 $1$ 还是 $1-2$。半梯度里的目标每步都会重新算，固定只发生在这次求导时。

考卷写 *minimize VE* 就最小化 $\sum_s\mu(s)[v_\pi(s)-\hat v(s,w)]^2$，这里得 $3/5$。写 *mean-update fixed point* 就解 $\mathbb E[h]=0$，先确认是哪种更新。写 *minimize sampled squared TD residual in expectation* 就对 $\mathbb E[\delta^2]/2$ 求导，这里得 $2/5$。

## 05 · 直接改动作概率，乘在对数梯度前的是什么
<!-- policy | 16,17,19 | REINFORCE 与 Actor–Critic -->

**从一次采样开始。** 对实际选中的动作，先算 $g_t=\nabla_\theta\log\pi_\theta(a\mid s)$。用一个数 $C_t$ 表示这次动作得到的反馈。每一步对策略参数的贡献是

$$\Delta\theta_t=\alpha_\theta\gamma^t C_t g_t$$

本课用起点目标 $J(\theta)=\mathbb E[G_0]$ 时保留 $\gamma^t$。若题中 $\gamma=1$ 或 $t=0$，外层因子就是 1。题目问一次更新，直接代入本次样本，不必先求出 $J$。

| 方法 | 反馈 $C_t$ 和价值更新 | 实现时看哪一步 |
|---|---|---|
| **REINFORCE**<br>蒙特卡洛策略梯度 | $C_t=G_t$<br>`C = G[t]` | 走完一局，倒推每一步的实际回报。用该回报乘所选动作的对数梯度。 |
| **REINFORCE with Baseline**<br>带基线 | $C_t=G_t-b(s)$<br>`C = G[t] - b(s)` | 从实际回报减一个不依赖当前动作的基准。仍要等回合结束。 |
| **REINFORCE with Learned Baseline**<br>学习得到的基线 | $C_t=G_t-V_w(s)$<br>$\Delta w=\alpha_w C_t\nabla_w V_w(s)$<br>`C = G[t] - V(s)` | 有两个模型，但价值模型拟合的是完整回报 $G_t$。只看到 $V_w$ 还不能判为单步方法。 |
| **One-step Actor–Critic (AC)**<br>单步行动者与评论家 | $C_t=\delta_t=r+\gamma V_w(s')-V_w(s)$<br>$\Delta w=\alpha_w\delta_t\nabla_w V_w(s)$<br>`C = r + gamma*V(s2) - V(s)` | 第一步一结束就能更新。先算同一个旧 $\delta_t$，actor 乘 $g_t$，critic 乘价值梯度。 |

**同一条路，方向相反。** 沿用 A 右转得 1、B 右转得 0 的记录，$\gamma=0.5$。这里另给状态价值 $V(A)=1.5,V(B)=2$。第一次动作的完整回报是 1。带基线时 $C_0=1-1.5=-0.5$，单步时 $C_0=1+0.5(2)-1.5=+0.5$。一个看到了 B 后来只拿 0 分，一个在到达 B 时就用了估值 2。

若右转概率 $p=\sigma(\theta)=1/2$，右转的 $g=1-p=1/2$，步长 $0.1$，第一次动作对参数的贡献依次为 $+0.05$（无基线）、$-0.025$（减当前价值）、$+0.025$（单步）。见 [A2.1](exercises.html#a2-1)。

### 对数梯度到底怎样算

| 策略参数化 | 选中动作 $a$ 后的公式 | 最容易写错的地方 |
|---|---|---|
| **Sigmoid**，两动作共用一个参数 | $p=\pi(R)=\sigma(\theta)$<br>$g_R=1-p,\quad g_L=-p$ | $p(1-p)$ 是 $p$ 的导数。再除以所选动作的概率才是对数梯度。 |
| **Softmax**，独立 logits | $\pi_a=e^{h_a}/\sum_u e^{h_u}$<br>$\partial_{h_j}\log\pi_a=\mathbf1\{j=a\}-\pi_j$ | 选中动作的 one-hot 向量减整条概率向量，各分量和为 0。 |
| **Linear softmax**，共享线性偏好 | $h_a=\theta^\top x(s,a)$<br>$g=x(s,a)-\sum_u\pi_u x(s,u)$ | 这次要相减的是特征向量。 |

**如果代码里写的是最小化 loss。** 单步 actor 损失可写成 `-discount * C.detach() * logp`，其中 `discount` 是 $\gamma^t$，`logp` 是所选动作的对数概率。负号把梯度下降变成对策略目标的梯度上升。

若题目问 **Policy Gradient Theorem**，在固定起点、有限期望回合长度、$\gamma=1$ 且可交换求导与期望时，写 $\nabla J=\sum_s\eta(s)\sum_a q_\pi(s,a)\nabla\pi_\theta(a\mid s)$。$\eta(s)$ 是期望访问次数。若换成归一化分布 $\mu(s)$ 并省去平均回合长度，只能写正比。

**为什么基线可减，critic 却可能带偏方向。** 固定状态后 $\mathbb E[g_t\mid s]=\sum_a\nabla_\theta\pi_\theta(a\mid s)=0$，所以动作无关基线的期望贡献为零。若 $V=v_\pi+e$，则 $\mathbb E[\delta\mid s,a]=A_\pi(s,a)+\gamma\mathbb E[e(s')\mid s,a]-e(s)$。其中 $A_\pi=q_\pi-v_\pi$。最后一项会在按动作平均梯度时消去，下一状态的误差可能随动作而变。练 [S27 外层折扣](exercises.html#s27)。

## 06 · PPO 到底裁哪边
<!-- ppo | 19,21 | PPO 裁剪与梯度 -->

Proximal Policy Optimization（PPO，近端策略优化）保留旧策略采到的动作、旧概率和已算好的优势 $\hat A$，更新时重新计算**当前策略对那个动作的概率**。$r$ 是奖励，下面用 $\rho$ 表示课件里的概率比 $r_t$。

$$\rho=\frac{\pi_\theta(a\mid s)}{\pi_{\rm old}(a\mid s)},\quad l=1-\epsilon,\quad u=1+\epsilon$$

$$\ell=\min\{\rho\hat A,\operatorname{clip}(\rho,l,u)\hat A\}$$

| 方法或情况 | 要最大化的单项 | 实现时看哪一步 |
|---|---|---|
| **Unclipped surrogate**<br>未裁剪代理目标 | $\ell=\rho\hat A$ | 旧概率固定。$\nabla_\theta\rho=\rho g_t$，先求导再代入 $\rho=1$。 |
| **PPO-Clip**<br>正优势 $\hat A>0$ | $\ell=\hat A\min(\rho,u)$ | 只在**上边**变平。$\rho<u$ 时斜率为 $\hat A$，$\rho>u$ 时为 0。 |
| **PPO-Clip**<br>负优势 $\hat A<0$ | $\ell=\hat A\max(\rho,l)$ | 只在**下边**变平。$\rho<l$ 时斜率为 0，$\rho>l$ 时为 $\hat A$。 |
| **PPO total loss**<br>最小化总损失 | $L=-\overline{\ell}+c_VL_V-c_H\overline H$ | 最大化的 actor 项和熵奖励都带负号。价值损失前是正号。若只问 actor objective，只写裁剪项的平均。 |

**读代码。** `rho = exp(logp - old_logp)`。只对当前的 `logp` 求导。`gain = min(rho * A, clip(rho, l, u) * A)` 逐样本比较，最后才对整批取平均。

**不要先把比值截断就结束。** 设 $\hat A=-2,\epsilon=0.2$。当 $\rho=1.4$，原乘积为 $-2.8$，裁剪乘积为 $-2.4$，选择更小的 $-2.8$，斜率仍为 $-2$。当 $\rho=0.6$，两数为 $-1.2,-1.6$，取 $-1.6$，斜率为 0。少选坏动作已经够多，继续少选就不再额外奖励。

上表的斜率是对 $\rho$ 求导。对 $\theta$ 求导还要乘 $\rho g_t$。非零优势在生效的折点不可导，零优势时整条为 0。平台只让这条样本的裁剪项失去梯度，其他项仍能改参数。

**先算优势，再用优势。** [A2.2(a)](exercises.html#a2-2-a) 直接给了 $\gamma=1$ 的递推 $\hat A_t=\delta_t+\lambda\hat A_{t+1}$，按题从后往前算即可。Actor 用 $\hat A_t$，critic 拟合 $y_t=V_{\rm old}(s_t)+\hat A_t$，$L_V=\overline{(V_w-y)^2}/2$。$H=-\sum_a\pi_a\log\pi_a$。$\lambda$ 管优势怎么估，$\epsilon$ 管目标在哪里变平。练 [共享参数 A2.2(d)](exercises.html#a2-2-d) 和 [样卷 Q1(c)](sample-final.html#q1-c)。

## 07 · 给的是示范、偏好对，还是新生成的回答
<!-- feedback | 22,23,24,25 | SFT、奖励模型与 RLHF -->

RLHF 是 Reinforcement Learning from Human Feedback。把一条回答写成 $y=(y_1,\ldots,y_T)$。第 $t$ 步的状态是提示与已写前缀 $h_t=(x,y_{<t})$，动作是下一个 token $y_t$。评分一条完整回答时，$\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid h_t)$。计入生成的 EOS，跳过提示和 padding。

| 方法 | 关键公式 | 直接训练谁 |
|---|---|---|
| **Supervised Fine-Tuning (SFT)**<br>监督微调 | $L=-\sum_t\log\pi_\theta(y_t^*\mid x,y_{<t}^*)$ | **策略。** 每步用示范前缀预测示范里的下一个词，即 teacher forcing。 |
| **Sequence REINFORCE**<br>整句结果奖励 | $\Delta\theta\propto R(x,y)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid h_t)$ | **策略。** 当前模型生成，只有终局奖励且 $\gamma=1$ 时所有 token 分享同一回报。每步梯度仍可不同。 |
| **Bradley–Terry reward model**<br>偏好奖励模型 | $P=\sigma(r_w-r_l)$<br>$L_{\rm RM}=-\log P$ | **奖励模型。** 读入一对回答，输出两个标量分数。只选最佳的 B 时仅记 $B\succ A,B\succ C$，不能推断 A 与 C 的顺序。 |
| **PPO-based RLHF**<br>人类反馈强化学习的 RL 阶段 | $k_t=\log(\pi_{\rm old}/\pi_{\rm ref})$<br>$\tilde r_t=\mathbf1\{t=T\}r_\phi(x,y)-\beta k_t$ | **策略和 critic。** 旧策略生成，冻结奖励模型给整句打分。先修正每个 token 的奖励，再用优势做 PPO。 |
| **Direct Preference Optimization (DPO)**<br>直接偏好优化 | $d_y=\beta\log(\pi_\theta(y\mid x)/\pi_{\rm ref}(y\mid x))$<br>$L=-\log\sigma(d_w-d_l)$ | **策略。** 固定偏好对直接进入策略损失。使用冻结参考，不另训奖励模型或 critic。 |

**分清两个时间点。** PPO 式 RLHF 收集数据时用旧策略和参考策略算 $k_t$，固定奖励。优化时才重算 $\rho_t=\pi_\theta/\pi_{\rm old}$。两个比都取同一前缀下同一个已记录 token。旧策略在换批次时刷新，参考策略在该训练阶段固定。

**课件手算。** $\gamma=\lambda=1$，某回答的三步 $k_t$ 为 $(0.2,-0.1,0.4)$，末尾得 1，$\beta=0.1$。奖励为 $(-0.02,0.01,0.96)$。首步回报 $0.95$，旧价值 $0.40$，故 critic 目标 $0.95$，actor 优势 $0.55$。当前概率从旧的 $0.5$ 变成 $0.7$，比率 $1.4$，取 $\epsilon=0.2$ 得裁剪项 $1.2\times0.55=0.66$。

对照 [样卷 Q3](sample-final.html#q3) 和 [S28](exercises.html#s28)。完整无并列排序可构造 $K(K-1)/2$ 个比较对。每道题的平均成对损失等于总损失除以这道题的偏好对数量。

## 08 · 都有 sigmoid，分差从哪来
<!-- dpo | 23,24,25 | Bradley–Terry 与 DPO -->

固定同一个提示，把胜者和败者记作 $w,l$。目标胜率为 $u$，预测为 $P=\sigma(z)$。硬标签取 $u=1$，作业里的软标签取 $u=1-\varepsilon$。先背共同的外层，再换分差的来源。

$$L=-u\log P-(1-u)\log(1-P),\quad \frac{dL}{dz}=P-u$$

| 方法 | 分差或梯度 | 实现时看哪一步 |
|---|---|---|
| **Reward Modeling (RM)**<br>直接打分 | $z=r_w-r_l$<br>$\partial_{r_w}L=P-u$，$\partial_{r_l}L=u-P$ | 两个数是奖励模型的输出。分数偏导互为相反数。 |
| **Hard-label DPO**<br>硬偏好 | $z=\beta\log\frac{\pi_w q_l}{\pi_l q_w}$<br>$\nabla L=\beta(P-1)(g_w-g_l)$ | 两个数来自当前策略和冻结参考的整句对数概率比。先做胜者减败者。 |
| **Soft-label DPO**<br>软偏好 | $\nabla L=\beta(P-u)(g_w-g_l)$ | 分差不变，目标胜率换成 $u$。即便记录的是胜者，若 $P>u$，梯度下降也会压低过高的预测。 |

这里 $\pi_j=\pi_\theta(y_j\mid x)$，$q_j=\pi_{\rm ref}(y_j\mid x)$，$g_j=\nabla_\theta\log\pi_j$。两条回答均有正概率，$\beta>0$。上表是**损失梯度**，写参数更新要再用 $\theta^+=\theta-\alpha\nabla L$。

**为什么要除参考概率。** 在有限回答集上，$q_y>0$，奖励有限。最大化 $\mathbb E_\pi[r]-\beta D_{\rm KL}(\pi\Vert q)$ 得 $\pi^*_y=q_y e^{r_y/\beta}/Z$，其中 $Z=\sum_y q_y e^{r_y/\beta}$。反解 $r_y=\beta\log(\pi^*_y/q_y)+\beta\log Z$。同一提示下胜负相减，最后一项抵消。若当前策略恰好等于参考，即使两者都更常生成胜者，预测偏好也只有 $1/2$。

**[A2.3(d)](exercises.html#a2-3-d) 的符号。** 参考为 $(1/4,3/4)$，当前各半，$\beta=1$。$z=\log3$，$P=3/4$。单参数 sigmoid 下 $g_w-g_l=1$，目标 $u=2/3$，损失导数为 $1/12$，所以从零用步长 $1/2$ 下降得到 $-1/24$。若同一对换成硬标签，导数变为 $-1/4$，更新方向正好相反。

## 09 · 同一题采多条回答，怎样把分数变成优势
<!-- group | 28,29 | RLVR、组内基线与 GRPO -->

**RLVR 问谁给分，GRPO 问怎样用分。** 同一个提示采 $G>1$ 条回答，得分 $R_i$，均值 $\bar R=\sum_i R_i/G$。这里的 $G$ 是条数，$G_t$ 才是折扣回报。

| 方法 | 核心公式 | 实现时看哪一步 |
|---|---|---|
| **RL with Verifiable Rewards (RLVR)**<br>可验证奖励 | $R_i=\mathbf1\{\text{all pass}\}$ 或 $R_i=j_i/K$ | 由规则或测试给分。通过 3 个共 4 个测试，要求全过得 0，按比例得 0.75。可以把这个分数交给不同的更新方法。 |
| **Full-group baseline**<br>含自己的均值 | $C_i=R_i-\bar R$ | 本条的奖励也在均值里。按原始奖励中心化时，期望梯度缩为原来的 $(G-1)/G$。 |
| **Leave-one-out baseline**<br>留一法 | $b_{-i}=\frac{1}{G-1}\sum_{j\ne i}R_j$<br>$C_i=R_i-b_{-i}$ | 排除本条。同题独立采样时基线与本条独立，原始奖励梯度的期望得到保留。 |
| **Group Relative Policy Optimization (GRPO)**<br>组相对策略优化 | $s_R^2=\frac1G\sum_j(R_j-\bar R)^2$<br>$\hat A_i=\frac{R_i-\bar R}{s_R+\delta}$ | 用总体标准差，$\delta>0$ 防止除零。每条回答内部共享一个优势。逐 token 算比率，省去独立 critic。 |

**适用条件。** 固定提示、固定奖励函数、独立同策略采样，并且在标准化、裁剪、长度加权之前，$R_i-\bar R=\frac{G-1}{G}(R_i-b_{-i})$。不能把这个系数直接套在完整的 GRPO 梯度上。奖励全相同时，组内优势全为零，KL 项仍可能有梯度。

### 同样用 clip，和 PPO 差两步

**第一步，KL 放在哪。** GRPO 的 $\rho_{i,t}=\pi_\theta/\pi_{\rm old}$ 仍用于 PPO 裁剪项 $\ell$。另算 $z_{i,t}=\pi_{\rm ref}/\pi_\theta$，$k_{i,t}=z_{i,t}-\log z_{i,t}-1$，在组内标准化之后单独扣除。对 $z>0$ 有 $k\ge0$。固定前缀、两分布为正且动作从当前策略采样时，$\mathbb E[k]=D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})$。

**第二步，先除以哪个数。** 下面均写要最大化的策略目标。Week 9 的 PPO 已把 KL 修正计入奖励，$\hat A_{i,t}$ 可以逐步不同。Week 11 的 GRPO 先按每条回答的长度 $T_i$ 平均，再按组大小平均。

$$L_{\rm PPO}^{\rm W9}=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}\ell(\rho_{i,t},\hat A_{i,t})$$

$$L_{\rm GRPO}=\frac1G\sum_{i=1}^G\frac1{T_i}\sum_{t=1}^{T_i}[\ell(\rho_{i,t},\hat A_i)-\beta k_{i,t}]$$

**验算。** $(1,1,0,0)$ 的均值和总体标准差均为 $1/2$，忽略微小稳定项，优势为 $(1,1,-1,-1)$。再看 [S29](exercises.html#s29)，长短回答各自的平均贡献为 $1.1,-1$，长度为 2 和 4。按回答平均得 $0.05$，把六个 token 混在一起平均却得 $-0.3$。

## 10 · 蒸馏时谁先写，谁来评分
<!-- distill | 22,28,33 | 同策略蒸馏 OPD -->

在给定前缀 $h$ 上，学生给某个 token 的概率记为 $p_a$，冻结教师给它的概率记为 $q_a$，两者均为正。先圈出**前缀的来源**。

| 方法 | 关键公式 | 实现时看哪一步 |
|---|---|---|
| **Rejection sampling + SFT**<br>筛选示范再训练 | $L=-\sum_t\log\pi_S(y_t^*\mid h_t^*)$ | 教师生成，筛掉不合格回答。学生跟着保留的示范前缀学。 |
| **On-policy Distillation (OPD)**<br>同策略蒸馏 | $z_t=\log(q_a/p_a)$<br>$\Delta\theta_t\propto z_t\nabla_\theta\log p_a$ | 学生先生成。教师在学生实际走到的前缀给同一个 token 打分。更新时固定 $z_t$。 |
| **Multi-teacher OPD**<br>多教师蒸馏 | $z_t=\log(\pi_{T_{d(x)}}/\pi_S)$ | 按题目领域 $d(x)$ 选冻结专家。每题等权时，各领域按题数占比汇入总梯度。 |
| **OPD + outcome reward**<br>混合结果奖励 | $C_{i,t}=z_{i,t}+\alpha\hat A_i$<br>$\Delta\theta_{i,t}\propto C_{i,t}\nabla_\theta\log p_a$ | 逐词教师意见加整条回答的结果优势。这里 $\alpha$ 是混合系数，另有学习率。 |

**方向最容易抄反。** 在固定前缀处最大化 $-D_{\rm KL}(p\Vert q)$。学生按 $p$ 采样，所以更新权重是 $\log q_a-\log p_a$。教师给 0.1，学生给 0.4，结果优势为 1 且 $\alpha=0.5$，权重是 $\log(1/4)+0.5\approx-0.886$。即使最后做对了，中间一步仍可能被压低。见 [S30](exercises.html#s30)。

## 11 · 六个概率比放在一起检查
<!-- ratios | 10,21,24,25,29,33 | 概率比分母速查 -->

先问分子和分母**在给哪个事件算概率**。轨迹用乘积，整句对数概率用逐词求和，单个动作就只在同一状态查一次。伪代码中的 `logP` 指整句对数概率，`logp` 指单步对数概率。

| 场景 | 比值或对数比 | 拿来做什么 |
|---|---|---|
| **Off-policy MC** | $\prod_k\frac{\pi(a_k\mid s_k)}{b(a_k\mid s_k)}$<br>`prod(target / behavior)` | 目标除以行为。校正采样轨迹的贡献。 |
| **PPO / GRPO clipping** | $\pi_\theta/\pi_{\rm old}$<br>`exp(logp - logp_old)` | 当前除以采样时的旧策略。放进 clip，**不取对数**。 |
| **PPO 式 RLHF 收集数据** | $\log(\pi_{\rm old}/\pi_{\rm ref})$<br>`logp_old - logp_ref` | 旧策略除以固定参考。乘 $-\beta$ 后记入单步奖励。 |
| **DPO** | $\beta\log(\pi_\theta(y\mid x)/\pi_{\rm ref}(y\mid x))$<br>`beta * (logP - logP_ref)` | 当前除以参考。对两条完整回答分别算，胜者减败者。 |
| **GRPO 的 KL 项** | $z=\pi_{\rm ref}/\pi_\theta$<br>`exp(logp_ref - logp)` | 参考除以当前。再算 $z-\log z-1$，别把它放进 clip。 |
| **OPD 的反馈** | $\log(\pi_T/\pi_S)$<br>`logp_teacher - logp_student` | 教师除以学生。学生采样，教师更看好时该项为正。 |

**拿同一个 token 验算。** 已知 $\pi_{\rm old}=0.2,\pi_\theta=0.3,\pi_{\rm ref}=0.4$。裁剪处填 $0.3/0.2=1.5$。收集时的 RLHF 对数比为 $\log(0.2/0.4)=-\log2$。GRPO 的 KL 计算先填 $0.4/0.3=4/3$，再得 $1/3-\log(4/3)$。三个值都对，因为它们回答的三个问题不同。
