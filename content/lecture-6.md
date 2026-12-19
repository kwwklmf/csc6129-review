# CSC6129 · Week 6

## 13 | 4–11 | Definition | Linear approximation and generalization | 特征如何共享预测

In linear prediction $\hat v(s,w)=w^\top x(s)$, linearity is in the parameters. Shared features transfer an update to other states in proportion to their inner product.

### 中文解释

**怎样用少数几个数代替整张价值表？** 设要根据“是否有一项固定的基础收益”和“距出口的步数”估计回报。把状态 $s$ 的这些可观测数字排成一列，叫**特征向量** $x(s)$。给每项特征配一个可学习的数，合成**权重向量** $w$。假设 $x(s)=(1,2)^\top$、$w=(0.5,1)^\top$。上标 $\top$ 表示转置，$w^\top x(s)$ 表示对应位置相乘再相加，得到预测 $0.5\times1+1\times2=2.5$。我们把这个预测写作 $\hat v(s,w)$。学到的是共享的 $w$，以后即使换一个状态，也能代入它的特征算预测。

**梯度怎样读？** 只把第一个权重增加 $0.01$，上面的预测增加 $0.01$。只把第二个增加 $0.01$，预测增加 $0.02$。这些“只变一个参数，结果随它变化有多快”的斜率叫**偏导数**，写作 $\partial\hat v/\partial w_j$，其中 $j$ 指第几个权重。将各偏导排成一列就是**梯度** $\nabla_w\hat v$，本例为 $(1,2)^\top$。因此对任意线性预测都有

$$
\hat v(s,w)=w^\top x(s),\qquad \nabla_w\hat v(s,w)=x(s).
$$

- **独热编码（one-hot）** 给每个状态一个只在自己位置为 1 的向量。例如 $x(A)=(1,0)^\top$、$x(B)=(0,1)^\top$，预测就分别等于第一个和第二个权重，和查表一样。“线性”指对 $w$ 线性，原始观测 $z$ 也可以变成特征 $(1,z,z^2)^\top$。
- **State aggregation** 把若干状态分成一组，共享一个预测。课件的 1000 状态随机游走每 100 个状态一组，学得再久也只能得到 10 段常数。组内状态的差异无法表达。
- **重叠特征** 能让两个状态只共享部分权重。设 $e_A$ 是 A 处的目标值减当前预测，$\Delta w$ 是一次训练给权重加上的改变量。若在 A 做出 $\Delta w=\alpha e_A x(A)$，则 B 的预测改变 $\Delta\hat v(B)=\alpha e_A x(B)^\top x(A)$。例如课件令 $x(A)=(1,1,0,0)^\top$、$x(B)=(0,1,1,0)^\top$。两者都用到第 2 个权重，所以在 A 学习会通过它改变 B 的预测。这种能一次激活几项的表示叫 multi-hot。若两特征的内积为零，这一步对 B 的预测改变量也为零。
- 神经网络把输入经过多层可学习的变换得到预测，也能在训练时调整特征。反向传播（backpropagation）从输出往回逐层应用链式法则，算出每个权重的偏导。

### Proof

For a change $\Delta w$, direct subtraction yields $\hat v(B,w+\Delta w)-\hat v(B,w)=x(B)^\top\Delta w$. Substituting $\Delta w=\alpha e_A x(A)$ gives $\alpha e_A x(B)^\top x(A)$. Distinct one-hot state vectors have zero inner product. Group members with the same indicator have identical predictions for every possible weight vector, so differences inside the group cannot be learned.

## 13 | 12–15 | Result | Mean squared value error | 加权价值误差

For fixed $\pi$ and fixed state weights $\mu(s)\ge0$ summing to one, $\mathrm{VE}(w)=\sum_s\mu(s)(v_\pi(s)-\hat v(s,w))^2$. A constant prediction minimizing this error is the weighted mean.

### 中文解释

如果两个状态共用权重，在一个状态预测得更准可能会让另一个变差。为此给每个状态分配一个重要性权重 $\mu(s)$，这些权重非负且合计为 1。把每个状态的“真值减预测”平方，再按 $\mu$ 平均，得到**加权均方价值误差**（mean squared value error），简记 $\mathrm{VE}(w)$。平方使高估和低估都计入误差。

$$
\mathrm{VE}(w)=\sum_s\mu(s)[v_\pi(s)-\hat v(s,w)]^2,\qquad
\mu(s)\ge0,\quad \sum_s\mu(s)=1.
$$

$\mu$ 指定哪些状态更重要。若所有状态共享一个常数 $w$，求导得到 $2\sum_s\mu(s)[w-v_\pi(s)]=0$，故 $w^*=\sum_s\mu(s)v_\pi(s)$。课件例子中真值为 $(0,2)$，权重为 $(3/4,1/4)$，所以最佳预测为 $1/2$。访问频率能直接影响训练时的权重。

### Proof

Let $m=\sum_s\mu(s)v_\pi(s)$. Expand $v_\pi(s)-w=(v_\pi(s)-m)+(m-w)$. The weighted cross term vanishes because $\sum_s\mu(s)(v_\pi(s)-m)=0$. Hence $\mathrm{VE}(w)=\mathrm{VE}(m)+(w-m)^2$. This proves uniqueness. Within a positive-mass group, divide weights by the group mass and apply the same expansion.

## 13 | 14–19 | Algorithm | Gradient Monte Carlo | 完整回报的梯度更新

With fixed parameters, $S\sim\mu$, a differentiable prediction and $\mathbb E[G\mid S,w]=v_\pi(S)$, the expected update direction equals $-\tfrac12\nabla_w\mathrm{VE}(w)$.

### 中文解释

**拿到一个样本后怎样改权重？** 取一个数值目标 $U$，这一步把它固定。用一个数衡量预测离这个目标多远，称为**损失**（loss），越小越好。这里把单样本损失定义为 $\ell=\tfrac12(U-\hat v)^2$，因子 $1/2$ 用来约掉求导产生的 2。先对预测求导得 $\partial\ell/\partial\hat v=\hat v-U$，再乘“预测对权重的梯度”，这就是链式法则。为了降低损失，沿梯度的反方向迈一小步（gradient descent）。把更新后的权重记作 $w^+$，便有

$$
\nabla_w\ell=-(U-\hat v)\nabla_w\hat v,\qquad
w^+=w+\alpha(U-\hat v)\nabla_w\hat v.
$$

例如 $x=(1,2)^\top$、$w=(0.5,1)^\top$，预测 $2.5$，实际得到回报 $3$。取 $\alpha=0.1$，权重改变量为 $0.1(3-2.5)(1,2)^\top=(0.05,0.10)^\top$。新权重 $(0.55,1.10)^\top$ 给同一状态的预测变成 $2.75$，向目标靠近。这就是拿完整回报当目标的 Gradient Monte Carlo（梯度蒙特卡洛）。一般地，令 $U=G_t$，线性时得到 $w^+=w+\alpha[G_t-w^\top x(S_t)]x(S_t)$。当状态按 $\mu$ 采样且给定状态的完整回报对真值无偏时，

$$
\mathbb E[(G-\hat v)\nabla_w\hat v]
=\sum_s\mu(s)(v_\pi(s)-\hat v)\nabla_w\hat v
=-\tfrac12\nabla_w\mathrm{VE}(w).
$$

第一个等号先固定状态，预测和它的梯度都已确定，随机回报的条件期望就是 $v_\pi(s)$。第二个等号来自逐项求导，平方带来因子 2，对“真值减预测”求导又带来负号。因而平均更新方向正比于真实价值误差的负梯度。单个样本的更新未必使 VE 下降。

**同一个特征，换两种目标。** Week 6 第 17 页取 $x(A)=1,x(B)=2,w=1,\alpha=0.1$。在 A 观察到完整回报 3，Gradient MC 得 $w^+=1+0.1(3-1)\times1=1.2$，所以 A、B 的预测一起变成 $1.2,2.4$。下一节保留这组特征和初值，只看第一步转移，比较目标改变后更新有何不同。

**读第 18–19 页。** 1000 个状态从 500 出发，等概率选方向，距离在 1–100 均匀采样，左右越界分别得 $-1,+1$，其余为 0，$\gamma=1$。灰色区域表示访问权重。蓝线呈阶梯，是每 100 个状态共享一个预测的结果。

### 伪代码与代价

~~~text
Collect a complete episode from the fixed policy
G ← 0
For each step backward
  G ← R + γ G
  e ← G − prediction at S
  w ← w + α e times prediction gradient at S
~~~

稠密线性模型维数 $d$，轨迹长 $T$，记录状态编号并按需生成特征，时间 $O(Td)$、空间 $O(T+d)$。

### Derivation

For a fixed sampled target, differentiating $\tfrac12(G-\hat v)^2$ gives $-(G-\hat v)\nabla_w\hat v$. Holding $w$ fixed and conditioning on $S=s$, the prediction and derivative are constants. Replace the conditional mean of $G$ by $v_\pi(s)$ and sum with weights $\mu(s)$. This gives $\sum_s\mu(s)(v_\pi(s)-\hat v(s,w))\nabla_w\hat v(s,w)=-\tfrac12\nabla_w\mathrm{VE}(w)$. The identity applies to the stated sampling law at fixed weights. Reusing a trajectory while changing weights can introduce dependence.

## 14 | 21–28 | Algorithm | Semi-gradient TD and residual gradients | 目标该不该求导

Semi-gradient TD treats the bootstrapped target as fixed during differentiation. Its expected update can vanish away from the minimizer of the true value error. With $\delta=R+\gamma\hat v(S^\prime,w)-\hat v(S,w)$, the semi-gradient direction is $\delta\nabla_w\hat v(S,w)$. The negative gradient of the sampled half-squared residual is $\delta[\nabla_w\hat v(S,w)-\gamma\nabla_w\hat v(S^\prime,w)]$.

### 中文解释

**半梯度到底少求了哪一项？** 目标 $U(w)=R+\gamma\hat v(S',w)$ 和当前预测 $\hat v(S,w)$ 都依赖同一个 $w$。记 $\delta=U(w)-\hat v(S,w)$。

| 方法 | 用于更新的方向 | 目标中的 $w$ 怎么处理 |
|---|---|---|
| Semi-gradient TD(0) | $\delta\nabla_w\hat v(S,w)$ | 先算出目标数值，这一步当常量 |
| 对样本 $\tfrac12\delta^2$ 求完整负梯度 | $\delta[\nabla_w\hat v(S,w)-\gamma\nabla_w\hat v(S',w)]$ | 对两处预测都求导 |

第二行可以直接算出来。由 $\delta=R+\gamma\hat v(S',w)-\hat v(S,w)$ 得 $\nabla_w\delta=\gamma\nabla_w\hat v(S',w)-\nabla_w\hat v(S,w)$。再用 $-\nabla_w(\delta^2/2)=-\delta\nabla_w\delta$ 就得到表中的方向。若下一状态是终点，后续预测固定为零，它对权重的导数也是零。

**把差别算出来。** $x(A)=1,x(B)=2,w=1$，观察 $A\xrightarrow{0}B$，$\gamma=0.9,\alpha=0.1$。目标 $1.8$，误差 $0.8$。半梯度得到 $w^+=1+0.1(0.8)(1)=1.08$，同一条经验的目标随即变成 $0.9(2)(1.08)=1.944$。完整负梯度方向是 $0.8(1-1.8)=-0.64$，按相同步长更新得到 $w^+=1+0.1(-0.64)=0.936$。增大 $w$ 会把 A 的预测抬高，也会更快地抬高 B 决定的目标，同时对两处求导就能看到后一个效应。

**解题时分开三个问题。**

1. 最小化真实价值误差，解 $\nabla\mathrm{VE}(w)=0$ 并检查是否为最小值。
2. 求平均更新不动点。把一次转移给出的更新方向（还没有乘步长）记作 $h$。固定 $w$，在每个状态平均可能的转移，再按 $\mu(s)$ 加权，得到平均方向 $\bar h(w)=\sum_s\mu(s)\mathbb E[h\mid S=s]$。用半梯度 TD 时，$h=\delta\nabla_w\hat v(S,w)$。解 $\bar h(w)=0$ 就得到平均更新停下来的位置。单条样本的更新可以不为零。
3. 最小化 $J(w)=\tfrac12\mathbb E[\delta(w)^2]$，把目标也当作 $w$ 的函数求导。这个量衡量样本 TD 残差，和真实价值误差的定义不同。三者在作业 1 第 3 题里给出三个不同的数。

**读图。** 第 26 页沿用 10 个组，TD 和 MC 能表示的函数相同，但 TD 的阶梯在本实验中偏离真值更多。一个解能让平均更新为零，不代表每个样本的更新都为零。

### 伪代码与代价

~~~text
Sample one transition under the fixed policy
U ← R if terminal, else R + γ prediction at S′
Freeze U. Compute the error at S
Update w by α times error times the gradient at S
Advance to S′ and repeat until terminal
~~~

稠密线性特征每步 $O(d)$ 时间、$O(d)$ 空间。

### Derivation

With $\delta=R+\gamma\hat v(S',w)-\hat v(S,w)$, the negative derivative of the full sampled loss $\delta^2/2$ is $\delta(\nabla\hat v(S,w)-\gamma\nabla\hat v(S',w))$. Freezing the target removes the second term. For a concrete counterexample take equal state weights, $A\to B\to\bot$, rewards $0,1$, $\gamma=1$ and predictions $w,2w$. Then both true values are one. The derivative of the weighted value error is $5w-3$, giving $3/5$, whereas the mean semi-gradient direction is $[w+2(1-2w)]/2$, vanishing at $2/3$. Thus its fixed point need not minimize that error.

## 14 | 29–31 | Algorithm | Semi-gradient Sarsa and approximate Q-learning | 动作价值逼近

For differentiable action values, freeze the continuation when updating the current estimate. Sarsa uses the action that will be executed. A greedy backup may differ from behavior.

### 中文解释

**控制问题。** 将 $V$ 换成 $\hat q(S,A,w)$，用 $w^+=w+\alpha[U-\hat q(S,A,w)]\nabla_w\hat q(S,A,w)$。半梯度 Sarsa 的 $U=R+\gamma\hat q(S',A',w)$，沿用已经抽出的 $A'$。近似 Q-learning 的 $U=R+\gamma\max_a\hat q(S',a,w)$。终止时两者都只剩 $R$。

### 伪代码与代价

~~~text
Act using ε-greedy approximate scores and observe R, S′
Terminal → U ← R
Sarsa → sample A′, save it and bootstrap with its score
Q-learning → bootstrap with the largest successor score
Freeze U. Apply the current-pair semi-gradient step
Continue with the saved action for Sarsa
~~~

线性特征一次目标读取和更新 $O(d)$，遍历 $m$ 个动作选最大值 $O(md)$，逐个评分工作空间 $O(d)$。

### Proof

For a frozen $U$, the negative gradient of $(U-\hat q(S,A,w))^2/2$ equals $(U-\hat q)\nabla_w\hat q$. For linear features this is the error times $x(S,A)$. Sampling the next action from the policy gives the corresponding policy average in conditional expectation. Maximizing instead gives the greedy continuation. With one-hot features only one coordinate changes, recovering the tabular update. Shared features invalidate that coordinate-wise argument.

## 14 | 32–33 | Example | Moving targets and the deadly triad | 移动目标与发散

Function approximation, bootstrapping and off-policy training can jointly cause instability. The combination alone does not imply divergence.

### 中文解释

**稳定性。** 令 $x(A)=1,x(B)=2$，$R=0,\gamma=0.9,\alpha=0.1$。若只反复更新 $A\to B$，则 $\delta=(2\gamma-1)w$，每次 $w^+=[1+\alpha(2\gamma-1)]w$。令 $w_0$ 是初始权重，$w_k$ 是连续 $k$ 次这样更新后的权重。把每次的放大因子相乘即得 $w_k=1.08^kw_0$。当 $w_0=1$ 时它发散，因为目标比当前预测上升得更快。这个例子限定了采样方式，完整轨迹还会更新其他状态。

**Deadly triad** 包括函数逼近（参数耦合）、自举（目标依赖已有预测）、离策略学习（数据分布和目标策略分布不同）。三者并存可能导致不稳定，并非必然发散。表格 Q-learning 的收敛结论不能直接搬到这里。

只重复观察零奖励的 $A\to B$，预测分别是 $w,2w$，取 $\alpha=0.1,\gamma=0.9$。这里故意限制了采样方式。

### Proof

The current feature is one and the frozen target is $2\gamma w$. Hence $w^+=w+\alpha(2\gamma w-w)=[1+\alpha(2\gamma-1)]w$. Induction gives $w_k=[1+\alpha(2\gamma-1)]^kw_0$. For $w_0=1$ the factor is $1.08>1$, so this restricted sequence diverges. Additional sampled transitions could change the recurrence. For instance zero initialization with zero rewards stays zero even under the same multiplicative factor.
