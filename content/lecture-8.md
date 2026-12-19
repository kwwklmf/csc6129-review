# CSC6129 · Week 8

## 19 | 4–9,12–16 | Algorithm | One-step actor–critic | 同一个 TD 误差更新两次

An on-policy actor samples an action. A state-value critic forms a one-step prediction error before either parameter update. The actor uses it as a fixed advantage estimate and the critic takes a semi-gradient step. The shared error is $\delta_t=R_{t+1}+\gamma\hat v(S_{t+1},w)-\hat v(S_t,w)$ with zero continuation at a terminal state.

### 中文解释

**怎样在一局还没结束时就改进策略？** 单步 actor–critic（行动者–评论家）同时学习两个函数。**Actor** 输入状态 $s$，用参数 $\theta$ 输出选各动作的概率。**Critic** 输入同一个状态，用参数 $w$ 输出一个数 $\hat v(s,w)$，估计从这里出发的平均回报。执行一次动作后，已经知道奖励 $R_{t+1}$ 和落点 $S_{t+1}$。用“奖励加折扣后的落点估值”作目标，减去出发前的估值，就得到这一步比预期好多少的信号 $\delta_t$。它既可帮 critic 修正预测，也可告诉 actor 该怎样调整刚选动作的概率。

$$
\begin{aligned}
\delta_t&=R_{t+1}+\gamma\hat v(S_{t+1},w)-\hat v(S_t,w),\\
w^+&=w+\alpha_w\delta_t\nabla_w\hat v(S_t,w),\\
\theta^+&=\theta+\alpha_\theta\gamma^t\delta_t
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
\end{aligned}
$$

**操作顺序**是先采动作、观察转移、算一次 $\delta_t$，最后更新两组参数。终点价值为 0。Actor 把 $\delta_t$ 当常量，critic 对当前状态做半梯度。课件伪代码中的 $I$ 每局从 1 开始，每步乘 $\gamma$，等于 $\gamma^t$。

**再看路口例子，看同一次右转会收到什么反馈。** 在 A 右转得 1 分，在 B 右转得 0 分，折扣为 $0.5$。B 的另一条路得 4 分，两条路各占一半，所以 $V(B)=2$。用 $V(A)=1.5$ 当基线，REINFORCE 用这局的回报，得到 $1-1.5=-0.5$。单步 actor-critic 用下一状态的估值，得到 $1+0.5(2)-1.5=+0.5$。两者这一次会朝相反方向更新。若反复在 A 右转，B 有一半机会拿 4 分，此时完整回报为 3，减去基线后为 $+1.5$。两种结果的平均值正好是 $(-0.5+1.5)/2=+0.5$。

**课件手算。** 下面单独写的 $R$ 是即时奖励，动作标签 R 是 Right（向右）。$t=0$，$R=1,\gamma=0.9,V(S)=1,V(S')=2$，两步长均为 $0.1$。目标 $2.8$，$\delta=1.8$，表格 critic 更新到 $1.18$。抽中 R 且两个 logits 的梯度为 $(0.25,-0.25)$ 时，actor 的变化为 $(0.045,-0.045)$。这里不能拿更新后的 $1.18$ 再算一遍 $\delta$。

若两个动作的价值为 4 和 6、概率相同，状态价值是 5，优势分别为 $-1,+1$。课件第 15 页两个偏好一升一降，更新后 $\pi_R=3e^{0.09}/(1+3e^{0.09})\approx0.7665$。估计后续价值常能减少噪声，代价是可能引入偏差。

### 伪代码与代价

~~~text
Set I ← 1 at episode start
Sample A from the actor. Observe R, S′
Set successor value to 0 if terminal
Save δ ← R + γ V(S′) − V(S)
Critic ← critic + αw δ ∇V(S)
Actor ← actor + αθ I δ ∇log π(A|S)
I ← γ I. Advance until termination
~~~

每步两模型前向与反向合计 $O(C)$，参数 $O(d)$，不必保存整局。

### Derivation

With target $y=R+\gamma V(S')$ held fixed, differentiating $\tfrac12(y-V(S))^2$ gives $-\delta\nabla V(S)$. For the actor the exact centered return would be $G_t-V(S_t)$. Replacing its tail by $V(S_{t+1})$ gives the same $\delta$. Holding this signal fixed, the derivative of $I\delta\log\pi(A\mid S)$ is $I\delta\nabla\log\pi(A\mid S)$. Starting with one and multiplying by $\gamma$ after each step gives $I=\gamma^t$ by induction.

## 19 | 10–11 | Result | Advantage estimation and critic bias | 当前误差和后继误差

For a fixed policy and fixed critic $V=v_\pi+e$ with zero terminal value, the TD error has conditional mean $A_\pi(s,a)+\gamma\mathbb E[e(S')\mid s,a]-e(s)$. Exact values make it an unbiased advantage sample.

### 中文解释

**为什么 TD error 能估计 advantage？** 若 $V=v_\pi$，则

$$
\begin{aligned}
\mathbb E[\delta_t\mid s,a]
&=\mathbb E[R+\gamma v_\pi(S')\mid s,a]-v_\pi(s)\\
&=q_\pi(s,a)-v_\pi(s)=A_\pi(s,a).
\end{aligned}
$$

若固定 critic 的误差为 $e(s)=V(s)-v_\pi(s)$，把 $V=v_\pi+e$ 代回原式得

$$
\mathbb E[\delta_t\mid s,a]
=A_\pi(s,a)+\gamma\mathbb E[e(S')\mid s,a]-e(s).
$$

关键在于**乘上策略的对数梯度后再对动作取平均**。当前误差 $-e(s)$ 和动作无关，像 baseline 一样消掉。不同动作如果通往被高估程度不同的状态，下一状态误差就可能让 actor 偏向错误动作。若所有动作对应的条件期望误差相同，这项也会消掉。

### Derivation

With the first action fixed, the expected return equals $\mathbb E[R+\gamma v_\pi(S')\mid s,a]$ by conditioning on the first transition. Substitute $V=v_\pi+e$ in $R+\gamma V(S')-V(s)$. The true-value terms give $q_\pi(s,a)-v_\pi(s)$ and the errors give the stated remainder. In the expected actor update the term $-e(s)$ multiplies $\sum_a\nabla\pi(a\mid s)=0$. The remaining bias is $\gamma\sum_a\nabla\pi(a\mid s)\mathbb E[e(S')\mid s,a]$, which need not vanish when actions lead to different errors.

## 21 | 30–32 | Method | Probability ratio and PPO surrogate | 为什么旧概率要固定

For a batch sampled by $\pi_{\rm old}$, keep recorded actions, old probabilities and advantages fixed. The unclipped surrogate gradient at the snapshot equals the batch policy-gradient estimate.

### 中文解释

**问题从哪里来？** 收集一批轨迹成本高，希望在同一批数据上训练多次。反复更新后，当前策略可能逐渐偏离采样时的策略。PPO 用概率比重用记录下来的动作，并限制过度朝有利方向变化的额外收益。

#### 先固定一批数据

一次让策略与环境连续互动、记下经历叫 **rollout**。把若干段经历合起来就是一批训练数据（batch）。**旧策略**是收集这批数据时保存的参数副本，**当前策略**是接下来会被更新的模型。一个 epoch 表示把这批记录遍历一遍，minibatch 是从中取出、用于一次参数更新的小批记录。

1. 把采样策略和当时的价值函数分别保存为 $\pi_{\mathrm{old}}$ 和 $V_{\mathrm{old}}$，由这份策略采样。记录状态、动作、奖励和旧动作概率。
2. 用冻结的旧价值计算两个数。$\hat A_t$ 是给 actor 的优势估计，正负号表示应当鼓励还是抑制已选动作。$y_t$ 是让 critic 学着预测的价值目标。
3. 在这批数据上做多轮 minibatch 优化。固定旧概率、轨迹、优势和 $y_t$，重算当前策略概率和当前价值预测。
4. 用更新后的模型重新采样，再算新的一批优势。

固定记录中的状态和动作，将“当前再选这个动作的概率”除以“采样时选它的概率”，记作 $\rho_t(\theta)$。比值大于 1 表示这个动作现在更容易被抽中。用该比值给优势加权，再对批内记录求算术平均，这个平均记作 $\widehat{\mathbb E}_t$。得到更新策略用的近似目标（surrogate objective）$L^{\mathrm{sur}}$。课件也用 $r_t(\theta)$ 写这个比值。

$$
\rho_t(\theta)=\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\mathrm{old}}(A_t\mid S_t)},\qquad
L^{\mathrm{sur}}(\theta)=\widehat{\mathbb E}_t[\rho_t(\theta)\hat A_t].
$$

分母固定，故 $\nabla\rho_t=\rho_t\nabla\log\pi_\theta(A_t\mid S_t)$。记采样策略的参数为 $\theta_{\mathrm{old}}$。当 $\theta=\theta_{\mathrm{old}}$ 时 $\rho_t=1$，梯度为 $\widehat{\mathbb E}_t[\hat A_t\nabla\log\pi_\theta(A_t\mid S_t)]$，与批量策略梯度估计一致。之后仍用原记录的状态和优势，不能把它当作新策略完整回报的精确目标。

**比值为 1，梯度为什么还能不为 0？** 如果把初始时刻的数值 1 先代进去再求导，就丢掉了分子随参数变化的信息。例如旧策略给右转 $0.4$，新策略给右转 $p=\sigma(\theta)$。初始 $p=0.4$ 时，$\rho=p/0.4=1$，但 $\partial_\theta\rho=p(1-p)/0.4=0.6$。要先对当前策略求导，再代入旧参数。

第 30 页中 A2C 将并行采样合并后同步更新。PPO 在同一批数据上多轮更新。这里的 $\widehat{\mathbb E}_t$ 是对批内记录取平均。旧概率 $0.20$ 变到 $0.28$，比率是 $1.4$。

### Derivation

For a fixed state and fixed action weights $A(a)$, support coverage gives $\sum_a\pi_{\rm old}(a)\frac{\pi_\theta(a)}{\pi_{\rm old}(a)}A(a)=\sum_a\pi_\theta(a)A(a)$. This only reweights actions at the recorded state. The denominator is a constant, so $\nabla r_t=r_t\nabla\log\pi_\theta(A_t\mid S_t)$. Differentiating the sample mean of $r_t\widehat A_t$ and then setting $\theta=\theta_{\rm old}$ sets every ratio to one, leaving the mean of $\widehat A_t\nabla\log\pi_\theta$. The old state distribution and advantage estimates remain fixed in subsequent passes.

## 21 | 33–34 | Result | PPO-Clip and piecewise derivatives | 裁剪的两段图像

For $0<\epsilon<1$ the clipped objective caps favorable gains and retains unfavorable penalties. The ratio itself may move outside the clipping interval. For fixed advantage $A$ and ratio $r>0$, the term being maximized is $A\min(r,1+\epsilon)$ for $A>0$, $A\max(r,1-\epsilon)$ for $A<0$, and zero for $A=0$.

### 中文解释

设 $0<\epsilon<1$，用 $l=1-\epsilon$ 和 $u=1+\epsilon$ 记下、上界。函数 $\operatorname{clip}(\rho,l,u)=\min\{u,\max\{l,\rho\}\}$ 把超出边界的比值换成最近的端点，区间内的值原样保留。比如 $\epsilon=0.2$ 时，$1.4$ 会被截成 $1.2$。用 $A$ 暂记该条记录的优势，比较原比值乘优势和裁剪后乘优势这两项，较小的叫 $\ell(\rho,A)$。PPO 要最大化其批平均 $L^{\mathrm{clip}}=\widehat{\mathbb E}_t[\ell(\rho_t,\hat A_t)]$。展开就是

$$
\ell(\rho,A)=\min\{\rho A,\operatorname{clip}(\rho,l,u)A\}
=\begin{cases}
A\min(\rho,u),&A>0,\\
A\max(\rho,l),&A<0,\\
0,&A=0.
\end{cases}
$$

**判断顺序。** 先看 $A$ 的正负，再判断概率变化是否有利。$A>0$ 时希望多选它，超过上界才停止奖励继续上升。$A<0$ 时希望少选它，低于下界才停止奖励继续下降。乘负数会反转大小关系，所以第二行要取 $\max$。

| $A$ | $\rho$ | $\rho A$ | $\operatorname{clip}(\rho,0.8,1.2)A$ | 取较小值 | $\partial\ell/\partial\rho$ |
|---|---:|---:|---:|---:|---:|
| $+2$ | 1.4 | 2.8 | 2.4 | 2.4 | 0 |
| $+2$ | 0.7 | 1.4 | 1.6 | 1.4 | $+2$ |
| $-2$ | 0.6 | −1.2 | −1.6 | −1.6 | 0 |
| $-2$ | 1.3 | −2.6 | −2.4 | −2.6 | $-2$ |

**重点看最后一行。** 一个表现差的动作反而被多选了 30%。若只用 clip，$\rho>1.2$ 后目标恒为 $-2.4$，再变差也没有纠正梯度。取最小值会保留 $-2\rho$，梯度仍为 $-2$。对参数的梯度还要乘 $\rho\nabla_\theta\log\pi_\theta$。除对应折点外，有利方向超限时斜率为 0，其余非零优势情形为 $A$。

单条样本进入平台只表示该项失去继续推动的梯度。其他样本通过共享参数仍能改变这个概率，比值仍然可能超出裁剪区间。

### Proof

Let $l=1-\epsilon$, $u=1+\epsilon$ and $c=\min(u,\max(l,r))$. For $A>0$, $\min(rA,cA)=A\min(r,c)=A\min(r,u)$ because $c\ge r$ below $l$. Its slope is $A$ for $r<u$ and zero for $r>u$. For $A<0$ the order reverses, giving $A\max(r,c)=A\max(r,l)$. Its slope is zero below $l$ and $A$ above $l$. The one-sided slopes disagree at the active corner. At $A=0$ the objective is identically zero. A flat term supplies no gradient, but another term sharing parameters can still change this ratio.

## 21 | 35–36 | Algorithm | Value loss, entropy and the PPO loop | 总损失与训练流程

Use fixed advantages and value targets throughout the optimization passes. The minimized loss is the negative clipped objective plus a weighted value loss minus an entropy bonus.

### 中文解释

要衡量 critic 离目标有多远，用 $L_V$ 表示其平均平方损失。若希望策略保留探索，也可奖励分布的**熵**（entropy）$H_t$，它衡量在当前状态选择有多不确定。两个动作各占一半时熵为 $\log2$，一项概率为 1 时熵为 0，约定 $0\log0=0$。课件取 $c_V>0$ 调节价值损失的权重，取 $c_H\ge0$ 调节熵奖励的权重。把三者写成供梯度下降使用的总损失，有

$$
\begin{aligned}
L_V(w)&=\widehat{\mathbb E}_t\!\left[\tfrac12(\hat v(S_t,w)-y_t)^2\right],\\
H_t&=-\sum_a\pi_\theta(a\mid S_t)\log\pi_\theta(a\mid S_t),\\
L_{\mathrm{total}}&=-L^{\mathrm{clip}}+c_VL_V-c_H\widehat{\mathbb E}_t[H_t].
\end{aligned}
$$

若题目说最小化总损失，actor 与熵奖励前面取负号，价值误差前面取正号。若题目只问策略目标（actor objective），应最大化 $L^{\mathrm{clip}}$。共享参数会同时收到多个损失项的梯度。

价值目标 $y_t=V_{\rm old}(S_t)+\hat A_t$。题目给出优势递推式时，先用旧价值算误差，再从末尾向前代入。$\lambda$ 控制优势估计，$\epsilon$ 控制策略裁剪。

### 伪代码与代价

~~~text
Snapshot policy and value function
Collect B records with old action probabilities
Compute fixed advantages and targets once
For K passes over minibatches
  Recompute current log probabilities and values
  Minimize the combined loss
Refresh snapshots and collect new experience
~~~

每条记录计算代价 $C$，优化 $O(KBC)$ 时间，批内标量 $O(B)$，另需模型与激活。这里不把网络计算当成常数次标量运算。

### Proof

For a frozen target $y$, the derivative of $(V-y)^2/2$ is $(V-y)\nabla V$. Gradient descent reduces this prediction loss locally for a sufficiently small step. Maximizing a utility $U$ is equivalent to minimizing $-U$, hence the actor and entropy bonus carry minus signs. Holding $y$ and the advantages fixed prevents extra target derivatives. At the snapshot the ratio equals one inside the clipping interval, so differentiating the ratio gives the ordinary score times the recorded advantage. Later passes optimize the frozen-batch surrogate and do not guarantee monotone true return.
