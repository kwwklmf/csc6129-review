# CSC6129 · Week 7

## 16 | 4–7 | Definition | Differentiable policy and softmax | 直接学习动作概率

A differentiable stochastic policy maps each state to nonnegative action probabilities summing to one. Positive probabilities on the sampled support allow finite log derivatives. Softmax over finite differentiable logits satisfies both requirements. It assigns $\pi_\theta(a\mid s)=e^{h_a}/\sum_b e^{h_b}$.

### 中文解释

**怎样直接学一个选动作的规则？** 前面先学 $Q$ 再挑最高分动作。这里把动作概率本身写成参数 $\theta$ 的函数 $\pi_\theta(a\mid s)$。$\theta$ 可以是一个数，也可以是一组权重。希望期望回报随参数调整而增大，于是按目标的梯度方向走一小步，称为**梯度上升**（gradient ascent）。

先让模型给每个动作一个实数偏好 $h_a=h(s,a,\theta)$，也叫 **logit**。要把任意实数变成总和为 1 的概率，可以先取指数 $e^{h_a}$ 得到正数，再除以所有动作指数之和。这种转换叫 **softmax**。$e$ 是自然指数的底，$\log$ 是它的反函数，即自然对数。分母里的 $b$ 遍历当前可用的各个动作。于是

$$
\pi_\theta(a\mid s)=\frac{e^{h_a}}{\sum_b e^{h_b}}.
$$

若动作是右（R）和左（L），偏好分别为 $\log3$ 和 0，则指数为 3 和 1，选右的概率是 $3/(3+1)=3/4$。两项同时加一个常数，相同的指数因子会在分子分母中约掉。若只训练右边的偏好 $\theta$，把左边固定为 0，选右的概率就是 $p=e^\theta/(1+e^\theta)=1/(1+e^{-\theta})$。这个把任意实数变成 $(0,1)$ 内概率的函数叫 **sigmoid**，记作 $\sigma(\theta)$。$\theta=0$ 时两动作各占一半。有限 logits 都给出正概率，差距很大时才接近确定性动作。

策略参数 $\theta$ 决定怎么选，价值参数 $w$ 可帮助训练。偏好只需反映相对次序，未必等于回报。连续改变偏好可以平滑改变概率，还能学会随机化或接近确定性的选择。

### Proof

Let $Z=\sum_b e^{h_b}$. All terms are positive, so $e^{h_a}/Z>0$ and the probabilities sum to $Z/Z=1$. Shifting every logit by $c$ multiplies numerator and denominator by the same factor $e^c$. Relative preferences alone determine the distribution. Dividing by $e^{h_a}$ gives $\pi_a=1/(1+\sum_{b\ne a}e^{h_b-h_a})$, tending to one if every gap in favor of $a$ tends to infinity.

## 16 | 8–10 | Example | Short corridor with switched actions | 为什么最优共享策略会随机

With a single right-action probability $0<p<1$ in all three states, reversed effects at state 2, reward $-1$ per move and no discount, the best shared policy has $p=2-\sqrt2$.

### 中文解释

**课件短走廊。** 三个非终止状态共用一个向右概率 $p$，第二个状态的左右动作效果反转。每走一步得 $-1$，$\gamma=1$。从第 1 格出发，完全向右会在前两格间往返，完全向左会留在起点。令 $v_i$ 是从第 $i$ 格起按这个 $p$ 行动的期望回报，最后一格向右进入价值为零的终点。要最大化的起点回报记作 $J(p)=v_1$。按每个动作的实际去向，用 Bellman 方程写出

$$
\begin{aligned}
v_1&=-1+(1-p)v_1+pv_2,\\
v_2&=-1+pv_1+(1-p)v_3,\\
v_3&=-1+(1-p)v_2.
\end{aligned}
$$

由第一式 $v_2=v_1+1/p$，代入后两式消去 $v_2,v_3$，得到

$$
J(p)=\frac{2p-4}{p(1-p)},\qquad
J'(p)=\frac{2(p^2-4p+2)}{p^2(1-p)^2}.
$$

找最大值时令斜率 $J'(p)=dJ/dp=0$，即解 $p^2-4p+2=0$。保留 $(0,1)$ 中的根 $p^*=2-\sqrt2\approx0.586$，两端回报都趋向负无穷，所以这是最大点，$J(p^*)\approx-11.66$。这与有限 MDP 可有确定性最优策略不矛盾，**这里限制所有状态使用同一个 $p$**。

### Derivation

Write the three state values as $u,v,w$. At the left boundary Left stays put, so $u=-1+(1-p)u+pv$, giving $v=u+1/p$. At state 3 Right exits, so $w=-1+(1-p)v$. Reversal at state 2 gives $v=-1+pu+(1-p)w$. Thus $p(2-p)(u+1/p)=-(2-p)+pu$. Solving gives $u=(2p-4)/(p(1-p))$. Its derivative is $2(p^2-4p+2)/(p^2(1-p)^2)$. The only root in $(0,1)$ is $2-\sqrt2$. Both endpoint limits are negative infinity, so the maximum equals $-6-4\sqrt2$. State-dependent deterministic choices are outside this restricted family.

## 16 | 11–17 | Theorem | Policy gradient theorem and visitation weights | 策略梯度与访问分布

For an episodic finite MDP with a fixed start, $\gamma=1$, bounded rewards, finite expected length and a differentiable policy with positive action probabilities, assume the dynamics do not depend on $\theta$ and the expectations can be differentiated. The exact gradient is the sum of action-value-weighted policy derivatives, weighted by expected visits. Writing $\eta(s)=\mathbb E_\pi[\sum_{t<T}\mathbf1\{S_t=s\}]$, we have $\nabla J=\sum_s\eta(s)\sum_a q_\pi(s,a)\nabla_\theta\pi_\theta(a\mid s)$.

### 中文解释

固定起点 $s_0$，回合期望长度有限，先取 $\gamma=1$。目标 $J(\theta)=v_{\pi_\theta}(s_0)=\mathbb E_\pi[G_0]$。直接对 $v_\pi(s)=\sum_a\pi_\theta(a\mid s)q_\pi(s,a)$ 求导时，$q_\pi$ 也会变。

**第一步，展开未来策略的影响。** 以下 $\pi$ 简写 $\pi_\theta$，$\nabla$ 都对策略参数 $\theta$ 求导。对乘积 $\pi_\theta(a\mid s)q_\pi(s,a)$ 求导得到两项。第一项只对当前动作概率求导，把这些项加起来，记作 $f(s)=\sum_a q_\pi(s,a)\nabla_\theta\pi_\theta(a\mid s)$。

第二项来自 $q_\pi$。第一步的动作已经给定，此时改变 $\theta$ 影响的是落点之后怎样行动。对考点 08 的 $q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+v_\pi(s')]$ 求导，环境概率和即时奖励固定，得到 $\nabla q_\pi(s,a)=\sum_{s'}p(s'\mid s,a)\nabla v_\pi(s')$。再对当前动作按策略平均。令 $P_\pi(s'\mid s)=\sum_a\pi_\theta(a\mid s)p(s'\mid s,a)$，即从 $s$ 按策略先选动作、再经环境转到 $s'$ 的总概率。例如路口 A 有两个等概率动作，只有右转会到 B。A 到 B 的概率就是 $0.5\times1+0.5\times0=0.5$。合并这两项得到

$$
\nabla v_\pi(s)=f(s)+\sum_{s'}P_\pi(s'\mid s)\nabla v_\pi(s').
$$

从 $s_0$ 开始递归代入，终点梯度为 0，每访问一次状态就贡献一次 $f(s)$。用指示函数 $\mathbf1\{S_t=s\}$ 记“这一步是否在 $s$”，是则取 1，否则取 0。把它在整局相加得到访问次数，再对各局取平均，记作 $\eta(s)=\mathbb E_\pi[\sum_{t=0}^{T-1}\mathbf1\{S_t=s\}]$。各状态平均访问次数之和是平均局长 $\mathbb E_\pi[T]$，除以它就得到状态访问的分布 $\mu(s)$。将这些项按状态汇总得到策略梯度定理。

$$
\nabla J=\sum_s\eta(s)f(s)
=\mathbb E_\pi[T]\sum_s\mu(s)f(s),\qquad
\mu(s)=\frac{\eta(s)}{\mathbb E_\pi[T]}.
$$

用访问次数 $\eta$ 时写等号。用归一化分布 $\mu$ 且省略正因子 $\mathbb E[T]$ 时只能写正比。未来访问分布的影响已通过递归计入。

**第二步，对动作采样。** 想用实际抽到的动作估计 $f(s)$，就要让每一项前面出现动作被抽到的概率。对正概率求对数梯度给出 $\nabla\log\pi=(1/\pi)\nabla\pi$，从而 $\nabla\pi=\pi\nabla\log\pi$。课件把这个对数梯度叫 score function 或 eligibility vector，它指出怎样改参数会提高该动作的对数概率。于是

$$
f(s)=\mathbb E_{A\sim\pi(\cdot\mid s)}
  [q_\pi(s,A)\nabla_\theta\log\pi_\theta(A\mid s)].
$$

**第三步，用实际回报代替未知的 $q$。** 因为 $\mathbb E[G_t\mid S_t,A_t]=q_\pi(S_t,A_t)$，对完整的 on-policy 轨迹有

$$
\nabla J=\mathbb E_\pi\left[\sum_{t=0}^{T-1}
   G_t\nabla_\theta\log\pi_\theta(A_t\mid S_t)\right]
\quad(\gamma=1).
$$

### Derivation

Let $f(s)=\sum_a q_\pi(s,a)\nabla\pi(a\mid s)$. Differentiate $v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$. Since $q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+v_\pi(s')]$, the product rule gives $\nabla v_\pi(s)=f(s)+\mathbb E_\pi[\nabla v_\pi(S')\mid s]$. The derivative of the terminal value is zero. Iterating from $s_0$ leaves the expected sum of $f(S_t)$ before termination. The remainder vanishes because the derivative is bounded over the reachable finite states and survival probability tends to zero.

Grouping by state gives $\nabla J=\sum_s\eta(s)f(s)$ where $\eta(s)$ counts expected visits. Summing counts gives $\mathbb E[T]$, so replacing $\eta$ by the normalized distribution requires multiplying by $\mathbb E[T]$. Now use $\nabla\pi=\pi\nabla\log\pi$ to express $f(s)$ as a conditional action average. Given $(S_t,A_t)$, the score is fixed and $\mathbb E[G_t\mid S_t,A_t]=q_\pi(S_t,A_t)$. Substitution gives the exact expectation $\mathbb E[\sum_{t<T}G_t\nabla\log\pi(A_t\mid S_t)]$.

## 16 | 18–22 | Result | Softmax log gradient and eligibility vector | 对数梯度和两种参数化

The softmax score equals the selected preference gradient minus its policy-weighted mean. For independent logits its component for action $b$ equals $\mathbf1\{b=a\}-\pi_b$.

### 中文解释

记 $h_a$ 为动作 $a$ 的偏好，$\pi_a=e^{h_a}/\sum_b e^{h_b}$。先取对数再求导。记 $\pi_a=\pi_\theta(a\mid s)$ 为所研究动作的概率，$\pi_b=\pi_\theta(b\mid s)$ 为求和中的一项。对分母取对数后，链式法则给出 $\nabla\log\sum_b e^{h_b}=(\sum_b e^{h_b}\nabla h_b)/(\sum_b e^{h_b})=\sum_b\pi_b\nabla h_b$。

$$
\log\pi_a=h_a-\log\sum_b e^{h_b},\qquad
\nabla\log\pi_a=\nabla h_a-\sum_b\pi_b\nabla h_b.
$$

若用状态和动作的特征向量 $x(s,a)$ 表示线性偏好 $h_a=\theta^\top x(s,a)$，每个偏好对 $\theta$ 的梯度就是该动作的特征。此时，结果为“被选动作的特征减去策略平均特征”。每个动作有独立的 logit 时，$\partial_{h_b}\log\pi_a=\mathbf1\{b=a\}-\pi_b$。

- **两个可训练 logits。** 若 $(h_R,h_L)=(\log3,0)$，则 $\pi_R=0.75$。抽中 R 时梯度为 $(0.25,-0.25)$。乘上 $\alpha G=0.1\times2$ 后，两个偏好各改变 $+0.05,-0.05$。新偏好差为 $\log3+0.1$，重新做 softmax 得 $\pi_R^+=3e^{0.1}/(1+3e^{0.1})\approx0.7683$。
- **单个可训练参数。** 若 $p=\pi(R)=\sigma(\theta)$，另一个 logit 固定为 0，则 $dp/d\theta=e^{-\theta}/(1+e^{-\theta})^2=p(1-p)$。乘上对数的导数 $1/p$ 得 $\partial_\theta\log p=1-p$，$\partial_\theta\log(1-p)=-p$。作业 2 使用这个参数化，别再额外更新一个 L 的参数。

**第 21 页的联系。** 单状态、只有即时奖励时，反馈换成 $R-b_0$。在 MDP 中，状态会变化，反馈需包含后续奖励。

### Derivation

Taking logs gives $\log\pi_a=h_a-\log\sum_b e^{h_b}$. The derivative of the second term before subtraction is $\sum_b e^{h_b}\nabla h_b/\sum_c e^{h_c}=\sum_b\pi_b\nabla h_b$. For linear preferences the derivative of $h_b=\theta^\top x(s,b)$ is $x(s,b)$. For independent logits the derivative of $h_a$ with respect to $h_b$ is the indicator of equality, giving the stated component. For one adjustable logit against zero, only its own component remains.

## 17 | 23–28 | Algorithm | REINFORCE and return-to-go | 延迟奖励和外层折扣

For the start-state objective $\mathbb E[G_0]$ under a differentiable positive on-policy distribution, the expected sum of $\gamma^tG_t\nabla\log\pi_\theta(A_t\mid S_t)$ equals the gradient, with policy-independent dynamics and valid differentiation under the expectation.

### 中文解释

**REINFORCE 学的是什么？** 用当前策略玩完一局。某个动作带来的回报超过平常水平，就沿着增大这个动作对数概率的方向更新，低于平常水平就反向更新。为每个状态给一个参照分，称为**基线**（baseline），记作 $b(s)$。最简单可取 $b(s)=0$，也可以用该状态的价值估计。这里的 $b(s)$ 输出分数，考点 10 的行为策略 $b(a\mid s)$ 输出概率。

令 $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ 表示本次抽中动作的对数梯度，$\alpha_\theta$ 为策略的步长，$\Delta\theta_t$ 为这一步对参数改变量的贡献。对起点目标 $J=\mathbb E[G_0]$，一局结束后有

$$
\Delta\theta_t=\alpha_\theta\gamma^t[G_t-b(S_t)]g_t,\qquad
\gamma^tG_t=\sum_{k=t}^{T-1}\gamma^kR_{k+1}.
$$

为什么 $G_t$ 前面还要乘一次 $\gamma^t$？$G_t$ 给紧随当前动作的奖励权重 1，而从起点看的 $G_0$ 给同一奖励权重 $\gamma^t$。把 $G_0$ 按第 $t$ 次动作拆开，前半是已经发生的奖励，后半恰好是 $\gamma^t G_t$。给定动作前的历史，前半已经固定，乘以该动作的对数梯度后取期望为零，因为固定状态下对数梯度的策略均值为零。因此起点目标在第 $t$ 步保留下来的回报权重正是 $\gamma^tG_t$。以奖励 $(1,-1,2)$、$\gamma=0.9$ 为例，三步 $G_t$ 为 $(1.72,0.8,2)$，加上外层折扣变成 $(1.72,0.72,1.62)$。

**读图。** 奖励 $(1,-1,2)$ 在 $\gamma=1$ 时给出 $(2,1,2)$。第 26 页短走廊曲线平均了 100 次运行。合适的步长能接近共享策略最优值，过大步长表现更差。完整回报需要等到终止，轨迹噪声可能很大，非线性目标也可能停在次优驻点。

### 伪代码与代价

~~~text
Sample a complete episode with current θ
Compute G[t] backward from zero
For each t accumulate γ^t G[t] times the log-policy gradient
Ascend once using the sum. Collect fresh data
~~~

以每步计算策略与梯度的代价为 $C$，记录长度 $T$ 的状态动作编号，参数维数 $d$。累计后更新的版本用时 $O(TC)$、存储 $O(T+d)$，不计模型临时激活。课件逐步列出每个贡献，固定采样参数求和便于证明。

### Proof

A trajectory probability is a product of policy probabilities and fixed initial and transition factors. Differentiating its logarithm gives $\sum_t g_t$ where $g_t=\nabla\log\pi_\theta(A_t\mid S_t)$. Thus $\nabla J=\mathbb E[G_0\sum_tg_t]$. Given the history before action $t$, $\mathbb E[g_t]=\sum_a\nabla\pi_\theta(a\mid S_t)=\nabla1=0$ conditionally. The earlier rewards are already known, so their products with $g_t$ have zero mean. The remaining discounted reward is $\sum_{k=t}^{T-1}\gamma^kR_{k+1}=\gamma^tG_t$. Summing proves the estimator.

## 17 | 29–31 | Result | State baselines and advantage | 基线为何不改变期望

An action-independent state baseline, held fixed in the actor update, preserves the expected score-weighted return. If it equals $v_\pi(s)$, the conditional mean feedback given $(s,a)$ equals $A_\pi(s,a)$. For every such baseline, $\mathbb E_{A\sim\pi_\theta(\cdot\mid s)}[b(s)\nabla_\theta\log\pi_\theta(A\mid s)]=0$.

### 中文解释

**为什么减 baseline 不改变期望？** 在固定状态 $s$，基线对当前抽出的动作不变，在更新策略参数时将它视为常量。

$$
\begin{aligned}
\mathbb E_{A\sim\pi}[b(s)\nabla_\theta\log\pi_\theta(A\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta 1=0.
\end{aligned}
$$

例如在一个状态用单参数 sigmoid 等概率选右或左，两种对数梯度分别是 $+1/2$ 和 $-1/2$。基线取 2 时，从样本梯度中扣掉的项分别是 $+1$ 和 $-1$，平均恰好为 0。合适的基线能缩小样本梯度的波动，能缩小多少则取决于基线的选择。若基线包含本次样本的信息，需重新检查独立性，见考点 28 的组均值。

**优势函数。** $A_\pi(s,a)=q_\pi(s,a)-v_\pi(s)$，所以 $\sum_a\pi(a\mid s)A_\pi(s,a)=0$。取精确基线 $v_\pi$ 时，给定 $(s,a)$，$G_t-v_\pi(s)$ 的均值就是该动作的优势。若回报 $-2$、基线 $-4$，差值 $+2$，这个动作仍值得鼓励。

### Derivation

Fix $s$ and write $g_a=\nabla\log\pi(a\mid s)$. Then $\sum_a\pi(a\mid s)b(s)g_a=b(s)\nabla\sum_a\pi(a\mid s)=0$. This proves preservation of the mean, even for an inaccurate fixed baseline. Conditional on action $a$, the mean of $G-v_\pi(s)$ is $q_\pi(s,a)-v_\pi(s)$. Averaging that advantage over actions gives zero. The second moment of the update contains $(G-b)^2\|g_a\|^2$, which can change with $b$, so equal mean does not imply equal or lower variance.

## 17 | 32–36 | Algorithm | REINFORCE with a learned baseline | 学习基线与两组参数

Fit a separate value predictor to complete returns. Use the same pre-update residual for the value and policy updates. This remains a Monte Carlo method.

### 中文解释

**学习基线。** 把价值预测 $\hat v(S_t,w)$ 当成基线，$w$ 是估值的参数，$\alpha_w$ 是它自己的步长。生成完整轨迹，先用旧参数算回报比基线高多少，记作 $d_t=G_t-\hat v(S_t,w)$。估值要向观察到的回报靠近，策略要调整产生该动作的概率。两次更新都用刚算出的同一份 $d_t$。

$$
w^+=w+\alpha_w d_t\nabla_w\hat v(S_t,w),\qquad
\theta^+=\theta+\alpha_\theta\gamma^t d_tg_t.
$$

这里 $w$ 用 Gradient MC 学回报。即使有价值网络，策略反馈仍来自完整回报，需等到终止。REINFORCE 可以有较高方差，单个样本方向也可能很差。学习率太大可能跨过较好的参数位置，目标若有多个局部峰值，沿梯度走也可能只到达其中一个。

**第 34 页。** 抽到 Right，原概率 $0.75$。实际 $G=-2$，预期 $-4$，差为 $+2$。两个步长都取 $0.1$，基线变成 $-3.8$，偏好变化 $(0.05,-0.05)$，向右概率升到 $0.7683$。第 35 页加基线后学得更快，两条曲线使用各自调过的步长。

### 伪代码与代价

~~~text
Collect an episode and compute returns
For each step save e ← G − V(S,w)
Update w by αw e ∇V(S,w)
Update θ by αθ γ^t e ∇log π(A|S)
~~~

设两模型每步计算和求导合计 $C$，共 $d$ 个参数。每局 $O(TC)$ 时间，存储轨迹和参数 $O(T+d)$。

### Proof

The negative gradient of $\tfrac12(G-\hat v)^2$ with the return held fixed is $(G-\hat v)\nabla_w\hat v$. For the actor, condition on the state and a baseline fixed before action selection. Its expected score product is $\hat v(s,w)\sum_a\nabla_\theta\pi_\theta(a\mid s)=0$. Thus the complete return may be centered by this value. No next-state prediction replaces any part of $G$, so this procedure still waits for the episode to end.
