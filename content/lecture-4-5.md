# CSC6129 · Week 4–5

## 10 | 6–8 | Method | First-visit and every-visit Monte Carlo | 首次访问和每次访问

For a fixed policy in an episodic task with integrable returns, MC estimates a value from complete sampled returns. First-visit MC uses the earliest visit per episode. Every-visit MC uses every occurrence.

### 中文解释

**不知道转移概率，仍然可以学价值。** 让同一策略实际玩很多局，收集它在某状态之后真正拿到的回报，用样本平均逼近该状态的期望。这就是蒙特卡洛（Monte Carlo，MC）预测。用经验回报 $G_t$ 估计条件期望。对一个状态的第 $N$ 次有效样本，更新 $V(s)\leftarrow V(s)+\alpha[G_t-V(s)]$。为什么取 $\alpha=1/N$ 就能算平均？用 $V_{\text{旧}}$ 表示前 $N-1$ 个回报的均值，它们合计 $(N-1)V_{\text{旧}}$。加入新回报后，均值是 $[(N-1)V_{\text{旧}}+G_t]/N=V_{\text{旧}}+(G_t-V_{\text{旧}})/N$。第一次访问时 $\alpha=1$，直接写入第一个回报。固定步长更重视近期经验，但即使学了很久也可能继续波动。

**First-visit 和 every-visit。** 设 $\gamma=1$，观察到 $A\xrightarrow{1}B\xrightarrow{2}A\xrightarrow{3}\mathrm{terminal}$。箭头上方的数是此次转移获得的奖励，terminal 指终点。三个时刻的回报为 $(6,5,3)$。首次访问法对 A 只用 6，每次访问法用 $(6+3)/2=4.5$。倒序算回报时，仍然按**正向时间最早**判断首次访问。同一局的多次回报通常相关。

### 伪代码与代价

~~~text
Record the earliest index of each state in an episode
G ← 0
For t from T−1 down to 0
  G ← R[t+1] + γ G
  s ← S[t]
  If every-visit or t equals the earliest index of s
    N[s] ← N[s] + 1
    V[s] ← V[s] + (G − V[s]) / N[s]
~~~

长度为 $T$ 的回合正序登记一次，倒序更新一次，表查询取常数时间时共 $O(T)$。用 $O(T)$ 保存轨迹，用 $O(N)$ 保存 $N$ 个状态的估计、次数和索引。

### Proof

At a visit to $s$, the return starting at that time has conditional mean $v_\pi(s)$ because the policy and transition law depend only on the present state. In particular a first visit depends only on the prefix, so it does not select the future. For independent episodes in which $s$ is reached, first-visit returns have this common mean. With finite variance $\sigma^2$ the average of $n$ such returns has variance $\sigma^2/n$, tending to zero. For every-visit MC, summing the conditional means over visit times gives expected episode return-sum equal to $v_\pi(s)$ times expected visit count. With independent episodes, integrable return-sums and positive finite expected count, their sample totals have a ratio tending in probability to $v_\pi(s)$. To see why, truncate each episode statistic at magnitude $K$. The bounded sample mean has variance at most $K^2/n$, so the probability of a deviation larger than $\epsilon$ is at most $K^2/(n\epsilon^2)$. The mean absolute truncation error tends to zero as $K$ increases, and the probability that the average truncation error exceeds $\epsilon$ is bounded by its expected absolute size divided by $\epsilon$. Taking $K$ large and then $n$ large proves convergence of each average. Their denominator tends to a positive mean, giving the ratio claim even with within-episode correlation.

## 10 | 9–11 | Algorithm | On-policy MC control and exploration | 探索与采样控制

MC control estimates action values from completed episodes, then makes the policy exploratory and greedy with respect to the estimates. An individual sampled improvement need not raise true performance.

### 中文解释

**从预测到控制。** 没有模型时，仅知道 $V(s)$ 通常无法直接比较动作。MC control 改为估计 $Q(s,a)$。令 $N(s,a)$ 记这一个状态动作对累计有几次被计入平均，$G$ 是本次访问后的实际回报。为了继续试到其他走法，采用 $\epsilon$-greedy（带探索的贪心策略）。每次以概率 $1-\epsilon$ 选当前最优动作，以概率 $\epsilon$ 在全部动作中均匀抽一个。

1. 用当前策略采完整一局，倒推 $G$，按题目规定筛选状态动作对的访问。
2. 对有效访问更新计数，令 $Q(s,a)\leftarrow Q(s,a)+[G-Q(s,a)]/N(s,a)$。
3. 把更新过的状态改成对 $Q$ 的 $\epsilon$-greedy，再采下一局。只选当前最大值可能永远漏掉被低估的动作。

若有 $m$ 个动作并选定一个贪心动作，探索时在全部动作中均匀选，则贪心动作概率为 $1-\epsilon+\epsilon/m$，其余各为 $\epsilon/m$。$\epsilon$-soft 只要求每个动作概率至少为 $\epsilon/m$。Exploring starts 则要求每个 $(s,a)$ 都有正概率成为起点，实际环境未必允许。

### 伪代码与代价

~~~text
Initialize Q, zero counts N and an ε-soft policy
Generate a full episode and record each pair’s first index
G ← 0
For t from T−1 down to 0
  G ← R[t+1] + γ G
  If t is the first index of pair z
    N[z] ← N[z] + 1
    Q[z] ← Q[z] + (G − Q[z]) / N[z]
Make each visited state ε-greedy. Repeat
~~~

长度 $T$，$U$ 个不同访问状态，每状态至多 $m$ 个动作。预记首次索引后，回报与改进需 $O(T+Um)$，不计采样。轨迹 $O(T)$，表格 $O(Nm)$，这里 $N$ 为状态数。

### Proof

Induct backward from the zero tail. Each assignment to $G$ adds exactly the current reward and discounts the already computed suffix, so the stored return is correct. The first-index test keeps the earliest forward occurrence even in reverse order. If the old average is $q$ over $n-1$ returns, then $q+(G-q)/n=((n-1)q+G)/n$. Finally an $\epsilon$-soft policy must allocate at least $\epsilon/m$ to each of $m$ actions. Placing the remaining mass on a maximizer gives the largest estimated policy average under these constraints. Estimation noise or a changing policy prevents a guarantee of true improvement after one episode.

## 10 | 12–14 | Result | Off-policy prediction and ordinary importance sampling | 行为策略、目标策略和覆盖

Let the target be $\pi$ and the sampling policy be $b$. Under shared dynamics and coverage, ordinary importance sampling of independent first-visit suffixes is unbiased for the target value, assuming integrability. Its variance can be large.

### 中文解释

目标策略 $\pi$ 决定想评估谁，行为策略 $b$ 决定谁在采样。两者相同时称 on-policy。用一个策略生成的数据学习另一个策略，称为 off-policy。直接平均 $b$ 的回报得到 $v_b$。要估 $v_\pi$，需要覆盖条件 $\pi(a\mid s)>0\Rightarrow b(a\mid s)>0$。

令 $\tau$ 是从时刻 $t$ 到终点的一条具体后续轨迹。$P_\pi(\tau\mid s)$ 和 $P_b(\tau\mid s)$ 分别表示从 $s$ 出发用两条策略走出它的概率。要让行为策略下较少出现的目标轨迹得到应有的分量，就用目标概率除以行为概率，这个权重记作 $\rho_{t:T-1}$，下标指参与计算的动作时刻。$\prod$ 与求和号的读法类似，只是将每一步的因子相乘。展开轨迹概率时，环境在分子分母中给出相同因子，逐项消去。

$$
\begin{aligned}
\rho_{t:T-1}
&=\frac{P_\pi(\tau\mid S_t)}{P_b(\tau\mid S_t)}
=\prod_{k=t}^{T-1}\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)},\\
\mathbb E_b[\rho G_t\mid s]
&=\sum_{\tau}P_b(\tau\mid s)
\frac{P_\pi(\tau\mid s)}{P_b(\tau\mid s)}G_t(\tau)
=v_\pi(s).
\end{aligned}
$$

式中的 $\mathbb E_b$ 按行为策略收集的轨迹取平均，$G_t(\tau)$ 是轨迹 $\tau$ 给出的具体回报。求和时 $P_b$ 与权重的分母相消，剩下的就是按目标策略求平均。对从同一状态采到的 $n$ 个独立样本，令 $\rho_i,G_i$ 是第 $i$ 个样本的权重和回报。普通重要性采样（ordinary importance sampling，IS）的估计量为 $\hat V_O=\frac1n\sum_i\rho_iG_i$，分母为样本数 $n$。固定策略、满足覆盖且按课件独立采样时，其期望等于要估的真值，这叫**无偏**。单次结果仍可能起伏很大。定量地，估计量的**偏差**是其期望减真值，随机量 $X$ 的**方差**是它离自身均值的平方距离的期望，即 $\mathrm{Var}(X)=\mathbb E[(X-\mathbb E[X])^2]$。若同时关心系统偏差和随机波动，可以用均方误差（mean squared error，MSE），即“估值减真值”的平方的期望。作业 A1.2 会把它展开为方差加偏差平方。若目标必选 Left，行为每次以 $1/2$ 选 Left，连续三次全部命中的轨迹权重为 8，任一步选 Right 则权重为 0。单条轨迹的估计甚至可以超过真实回报上界。

### 伪代码与代价

~~~text
total ← 0
For each of n independent episodes from s under b
  weight ← 1
  G ← 0
  discount ← 1
  For each observed action a and reward R at state u
    weight ← weight × π(a|u) / b(a|u)
    G ← G + discount × R
    discount ← discount × γ
  total ← total + weight × G
Return total / n
~~~

对固定起点，若每步概率可直接查表，处理总共 $L$ 步记录耗时 $O(L)$。顺序读入数据只需 $O(1)$ 额外空间。即使某条权重为 0，分母仍是全部样本数。

### Derivation

For a suffix from $s$, both trajectory probabilities factor into action probabilities and identical conditional transition probabilities. On sampled trajectories these factors cancel, giving $\rho=\prod_{k=t}^{T-1}\pi(A_k\mid S_k)/b(A_k\mid S_k)$. Coverage ensures no positive target mass is missing. Therefore
$$\mathbb E_b[\rho G\mid s]=\sum_{\tau:P_b>0}P_b(\tau\mid s)\frac{P_\pi(\tau\mid s)}{P_b(\tau\mid s)}G(\tau)=v_\pi(s).$$
Linearity gives the same mean for the sample average. A deterministic target and a behavior probability $1/2$ per specified action give weight $2^H$ on a matching length-$H$ suffix, zero otherwise. The second moment of the weight is $2^H$, explaining the variance risk.

## 11 | 16–19 | Algorithm | TD(0), bootstrapping and prediction | 一步预测和自举

For a fixed prediction table and on-policy transitions, the expected TD error conditional on the current state equals the Bellman expectation backup minus the current value. Individual errors can remain nonzero at the true value. The update is $V(S_t)\leftarrow V(S_t)+\alpha[R_{t+1}+\gamma V(S_{t+1})-V(S_t)]$, with zero terminal value.

### 中文解释

如果一局很长，能在还没走完时就改估值吗？时序差分（temporal difference，TD）让两个相邻时刻的估值彼此校正。把 $G_t=R_{t+1}+\gamma G_{t+1}$ 中尚未观察到的 $G_{t+1}$ 换成当前的 $V(S_{t+1})$。这种用已有估计构造学习目标的方法叫 **bootstrapping（自举）**。只向前看一步便自举的基础方法记作 TD(0)。用 $Y_t$ 记目标，$\delta_t$ 记这次的时序差分误差，即目标减当前预测。

$$
Y_t=R_{t+1}+\gamma V(S_{t+1}),\quad
\delta_t=Y_t-V(S_t),\quad
V(S_t)\leftarrow V(S_t)+\alpha\delta_t.
$$

下表把一次转移 $(S_t,A_t,R_{t+1},S_{t+1})$ 简写为 $(S,A,R,S')$。**采样**指只使用这次实际出现的转移，**自举**指目标中用到了已有估值。这是两个可以分别判断的问题。

| 预测方法 | 目标 | 需要模型 | 自举 | 何时更新 |
|---|---|---|---|---|
| DP | $\mathbb E_\pi[R+\gamma V(S')\mid S=s]$ | 是 | 是 | 已知模型即可计算 |
| MC | $G_t$ | 否 | 否 | 完整回报到手后 |
| TD(0) | $R+\gamma V(S')$ | 否 | 是 | 每次转移后 |

完整回报把以后所有随机动作和结果都带进同一个样本，所以 MC 的目标可能波动很大。TD 观察一次转移就能更新，代价是后继状态估得不准时，目标的均值也可能偏离真值。

固定 $V$ 时，$\mathbb E_\pi[\delta_t\mid S_t=s]=(T_\pi V)(s)-V(s)$。如果 $V=v_\pi$，右侧为 0。单次误差仍然可能很大。在这个真值条件下，若还给定了动作 $a$，目标的期望为 $q_\pi(s,a)$，减去 $v_\pi(s)$ 就得到**优势**（advantage）$A_\pi(s,a)=q_\pi(s,a)-v_\pi(s)$。它表示指定这次动作比按策略随机选平均多得多少分。若路口 A 的价值为 $1.5$，右转的动作价值为 $2$，那么右转的优势就是 $2-1.5=0.5$。

### 伪代码与代价

~~~text
Initialize V with zero terminal value
Until termination
  Sample A from π at S and observe R, S′
  Y ← R if terminal, else R + γ V(S′)
  V(S) ← V(S) + α (Y − V(S))
  S ← S′
~~~

固定策略采样后每步 $O(1)$ 时间，全表 $O(N)$ 空间，仅需 $O(1)$ 临时量。

### Derivation

Separate $G_t=R_{t+1}+\gamma G_{t+1}$ and substitute the current estimate for the unknown tail. Conditioning on $S_t=s$ gives
$$\mathbb E[\delta_t\mid s]=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)[r+\gamma V(s')]-V(s).$$
At $V=v_\pi$, the conditional mean of the true tail at $s'$ equals $v_\pi(s')$, so the first term equals $v_\pi(s)$ and the difference is zero. A stochastic reward can still vary around that mean.

## 11 | 20–22 | Example | Random walk and learning curves | 随机游走与误差曲线

For the unbiased five-state walk with $\gamma=1$, zero rewards except $+1$ on right exit, the value at position $i=1,\ldots,5$ is $i/6$.

### 中文解释

**随机游走。** A 到 E 五个状态等概率左右移动，只在进入右端点时得 $+1$，$\gamma=1$。每个状态的价值就是从这里最终到达右端点的概率。由 $v(A)=v(B)/2$、内部状态取两邻居均值、$v(E)=[v(D)+1]/2$，得 $(1,2,3,4,5)/6$。两个终点的后续价值都为 0。

初值都为 $0.5$，$\alpha=0.1$，一局从 C 经 B、A 到左终点，奖励全为 0。在线 TD 处理前两步时，下一状态仍估为 $0.5$，所以只把 A 改为 $0.45$。MC 等到结束，看到三处回报都为 0，把三处都改为 $0.45$。课件用均方根（root mean square，RMS）误差画学习曲线。这里先把五个状态各自的“估值减真值”平方求平均，再开平方根。数值越小，整张价值表总体越准确。这组实验里 TD 的曲线较低。

**看图。** 第 22 页左图固定步长下估计仍有波动。右图把五个状态的均方根误差在 100 次实验上比较，本实验 TD 更低，不能推出任何任务上都更快。

### Proof

The total reward equals the indicator of right exit. Denote its probability by $u_i$ and set boundary probabilities $u_0=0,u_6=1$. Termination occurs almost surely because each block of six moves has a fixed positive chance of exit. Conditioning on the first move gives $2u_i=u_{i-1}+u_{i+1}$. All six differences are equal and sum to one, giving $u_i=i/6$. The boundary probability one represents the reward on entry. Both post-termination values are zero.

## 12 | 24–36 | Algorithm | Sarsa, Q-learning and Expected Sarsa | 三种动作价值目标

Sarsa samples the next action from its current policy and carries it forward. Expected Sarsa averages over the target policy. Q-learning uses a maximizing action even if behavior explores.

### 中文解释

**先写更新框架，再替换目标。** 预测时只给一个状态打分。控制时要比较动作，所以每次更新状态动作表里实际访问的那一格 $Q(S,A)$。若下一状态为 $S'$，在那里选出的动作记作 $A'$。Sarsa 的名字正来自一条记录的五项 State、Action、Reward、State、Action，即 $(S,A,R,S',A')$。除 Double Q 需指定哪张表外，统一用 $Q(S,A)\leftarrow Q(S,A)+\alpha[Y-Q(S,A)]$。下一状态终止时，所有方法都用 $Y=R$。

| 方法 | 非终止目标 $Y$ | 下一动作如何处理 |
|---|---|---|
| Sarsa | $R+\gamma Q(S',A')$ | 采到哪个 $A'$ 就用哪个，下一步也执行它 |
| Expected Sarsa | $R+\gamma\sum_a\pi(a\mid S')Q(S',a)$ | 用目标策略的概率加权平均 |
| Q-learning | $R+\gamma\max_a Q(S',a)$ | 假设下一步贪心，行为可以继续探索 |
| Double Q，更新 $Q_1$ | $R+\gamma Q_2(S',\arg\max_a Q_1(S',a))$ | $Q_1$ 选动作，$Q_2$ 评估，减少最大化偏差。更新另一张表时互换角色 |

**路口例题。** 在 A 右转得 1 分，到了 B 又右转得 0 分。B 的另一个动作左转可以得 4 分，两种动作各有一半概率。折扣仍取 $\gamma=0.5$。假设 B 的估值恰好准确，$V(B)=2$，$Q(B,\text{左})=4$，$Q(B,\text{右})=0$。以下都在处理从 A 右转的第一步。

| 要更新的量 | 怎样算未来 | 这次的目标 |
|---|---|---:|
| MC 更新 $V(A)$ 或 $Q(A,\text{右})$ | 等到结束，用实际拿到的后续 0 分 | $1+0.5(0)=1$ |
| TD(0) 更新 $V(A)$ | 到 B 即可，用 B 的估值 | $1+0.5(2)=2$ |
| Sarsa 更新 $Q(A,\text{右})$ | 在 B 确实选了右，取这个动作的估值 | $1+0.5(0)=1$ |
| Expected Sarsa 更新同一格 $Q$ | 对 B 的两个动作按策略取平均 | $1+0.5[0.5(4)+0.5(0)]=2$ |
| Q-learning 更新同一格 $Q$ | 按下一步选择估值最高的动作计算 | $1+0.5(4)=3$ |

表里填的是**目标**。例如旧 $Q(A,\text{右})=1.2$、步长 $0.1$，Sarsa 更新后为 $1.2+0.1(1-1.2)=1.18$。本例里 MC 和 Sarsa 恰好同为 1，因为在 B 选右就结束且动作估值准确。

**课件第 35 页的同一条经验。** $R=2,\gamma=0.9,\alpha=0.1$，旧 $Q(S,A)=4$。下一状态左右动作的 $Q$ 分别为 5 和 1，概率为 $0.9,0.1$，实际抽到 Right。每行都从 4 开始算。

| 方法 | 先算 $Y$ | 再算 $4+0.1(Y-4)$ |
|---|---|---|
| Sarsa | $2+0.9(1)=2.9$ | $3.89$ |
| Expected Sarsa | $2+0.9[0.9(5)+0.1(1)]=6.14$ | $4.214$ |
| Q-learning | $2+0.9(5)=6.5$ | $4.25$ |

Sarsa 用正在执行的同一策略挑下一动作，并把它带进目标，因而是同策略控制。Expected Sarsa 将下一动作换成对指定策略的平均。若执行行为与这个指定策略相同，就是同策略版本。Q-learning 的目标直接使用下一状态的最高分，可以一边探索一边估计贪心策略的价值。

**三个常见追问**

1. **Expected Sarsa 消除了什么随机性？** 给定刚观察到的 $R,S'$ 后，消除了抽下一动作产生的随机性。环境仍可能随机。若目标策略只在最大值动作间分配概率，目标与 Q-learning 相同。
2. **Q-learning 为什么离策略却不用整条轨迹的 IS？** 已知 $(S,A)$ 后，$(R,S')$ 的条件分布由环境决定。目标直接对下一动作取最大值，没有使用行为策略抽出的下一动作。行为策略仍决定哪些 $(S,A)$ 有机会被更新。
3. **悬崖行走为何 Sarsa 训练回报可能更高？** 掉下悬崖得 $-100$ 并回到起点，同一局继续。Sarsa 把未来探索失误也算进去，可能学出绕远的安全路线。Q-learning 学的是贪心执行时的近路，训练时带探索走近路容易掉下去。比较图画的是训练期间的实际回报。

**如果题目要求推导 Expected Sarsa**，先固定当前 $Q$ 表和观测到的 $R,S'$，只对 $A'\sim\pi(\cdot\mid S')$ 取条件期望。写出这一行就能解释为什么不需要环境模型。

$$
\mathbb E_\pi[Y^{\mathrm{Sarsa}}\mid R,S',Q]
=\sum_{a'}\pi(a'\mid S')\big[R+\gamma Q(S',a')\big]
=R+\gamma\sum_{a'}\pi(a'\mid S')Q(S',a').
$$

**悬崖图。** 第 32–33 页取 $\gamma=1$，平地每步 $-1$，两种方法训练时都以 $\epsilon=0.1$ 探索。比较训练回报时，必须算上偶然走错的代价。

### 伪代码与代价

~~~text
Start with S and an exploratory A
Execute A. Observe R and S′
Terminal → Y ← R
Otherwise choose one branch
  Sarsa → draw A′ now, use Q(S′,A′)
  Expected → use Σ π(a|S′) Q(S′,a)
  Q-learning → use max Q(S′,a)
  Y ← R + γ times the chosen continuation
Q(S,A) ← Q(S,A) + α (Y − Q(S,A))
If nonterminal, advance. Carry A′ for Sarsa
~~~

表空间 $O(Nm)$。已给下一动作时 Sarsa 目标 $O(1)$，显式平均或最大化 $O(m)$。用表扫描选贪心动作另需 $O(m)$。

### Derivation

Fix the current pair. The law of $(R,S')$ is the environment kernel regardless of how the pair was selected. Under on-policy continuation the next action has distribution $\pi(\cdot\mid S')$. Thus $R+\gamma Q(S',A')$ samples the action-value expectation backup. Its conditional mean given $R,S'$ is $R+\gamma\sum_a\pi(a\mid S')Q(S',a)$, removing only action-sampling noise. If all policy mass lies on maximizers, the weighted average is the maximum. This last target samples the optimality backup and uses no behavior-sampled continuation action, so a next-action likelihood ratio is unnecessary.

## 12 | 26,37,43–44 | Result | GLIE, convergence and Double Q targets | 收敛条件与双表目标

In a finite stationary MDP with bounded rewards, $0\le\gamma<1$, finite starting estimates, infinitely many visits to every pair and predictable per-pair step sizes in $(0,1]$ whose sum diverges and sum of squares converges, Q-learning converges to $q_*$ almost surely. For Sarsa also require greedy behavior in the limit. To update table 1 in Double Q, use $Y=R+\gamma Q_2(S',\arg\max_a Q_1(S',a))$ for a nonterminal successor.

### 中文解释

**收敛条件要连同结论一起记。** 有限折扣 MDP、奖励有界、每个状态动作对无限次更新，令 $\alpha_n(s,a)$ 为这**一对**第 $n$ 次更新的步长。还要求

$$
\sum_n\alpha_n(s,a)=\infty,\qquad \sum_n\alpha_n(s,a)^2<\infty.
$$

第一个条件使累计可调整的距离足够大，第二个条件让长期的随机波动能被平均掉。例如每对各自取 $\alpha_n=1/n$，调和级数发散，而平方和有限。表格 Q-learning 在这些条件下收敛到 $q_*$，行为策略无须趋向贪心。表格 Sarsa 收敛到最优的一条标准路线还要求极限贪心，同时无限探索（Greedy in the Limit with Infinite Exploration，GLIE）。固定 $\epsilon>0$ 时，Sarsa 的目标保留探索。简单地令 $\epsilon$ 很快衰减到 0 也不能确保充分探索。

**两表的选择与估值。** 即使两个动作的真值一样，一张用有限样本估计的表也可能把其中一个估高。取最大值会偏向挑中恰好估高的项。Double Q 每步选一张表更新，用这张表挑出下一动作，再查另一张表给这个动作打分，减弱这种最大化偏差。

**记忆例题。** 若下一状态的两动作在第一张表为 $(5,4)$，在第二张表为 $(1,8)$，第一张表选左，第二张表读左得 1。终点目标仍为当步奖励。查找需 $O(m)$，两张表仍是 $O(Nm)$ 空间。

### 伪代码与代价

~~~text
Given a transition (S, A, R, S′)
Choose the table i to update. Let j be the other table
Y ← R
If S′ is not terminal
  a* ← an action maximizing Qi(S′, a)
  Y ← R + γ Qj(S′, a*)
Qi(S, A) ← Qi(S, A) + α (Y − Qi(S, A))
~~~

这里仅比较指定页中的备份目标。若有 $N$ 个状态、每状态至多 $m$ 个动作，选动作需要 $O(m)$ 时间，查另一张表为 $O(1)$，存储两张表为 $O(Nm)$。

### Proof

For clarity take predictable step sizes in $(0,1]$ indexed by visits, finite initial values and fresh conditional samples. All iterates are bounded by $M=\max(\|Q_0\|_\infty,R_{\max}/(1-\gamma))$ because targets stay in this interval in absolute value and updates are convex combinations. Let $FQ$ be the expected greedy backup. The difference of two maxima is bounded by the largest difference of their entries, so $\|FQ-FU\|_\infty\le\gamma\|Q-U\|_\infty$. Iterates of $F$ have geometrically shrinking successive differences, hence a unique fixed point. Choosing a maximizing continuation at each step attains its value, while any other continuation is bounded above by it after unrolling and letting the discounted tail vanish. Thus it is $q_*$.

Write the sampled target as $(FQ)(s,a)+b_n+\xi_n$. Here $b_n=0$ for Q-learning. For Sarsa its magnitude is at most $2\gamma M$ times the conditional probability of choosing a nongreedy successor action, tending to zero under GLIE. The centered noise $\xi_n$ has conditional mean zero and bounded second moment. For each pair the weighted noise series converges almost surely. Indeed, stop a tail sum at its first crossing of magnitude $\eta$. Expanding its square eliminates cross terms by conditional centering, so the crossing probability is at most $4M^2\sum_{\rm tail}\alpha_n^2/\eta^2$ for deterministic visit schedules. For predictable schedules first stop before accumulated squared steps exceed an integer budget, then use the expected remaining stopped sum of squares, which tends to zero. Taking the union over integer budgets covers every square-summable path. Applying this bound for each rational $\eta>0$ gives the Cauchy property almost surely.

On each pair’s visits let $z^+=(1-\alpha)z+\alpha\xi$ and hold it fixed otherwise. The product of old factors tends to zero since $\prod(1-\alpha)\le e^{-\sum\alpha}$. By summation by parts, later weighted noise contributes at most twice the largest tail partial sum, tending to zero. Thus $z\to0$. Subtract $z$ from $Q-q_*$. At updates the remainder averages its previous entry with $(FQ-Fq_*)_i+b_n$. If $L=\limsup\|Q-q_*\|_\infty$, these inputs eventually have magnitude at most $\gamma(L+\eta)+\eta$. Infinite visits remove each old entry’s influence. Finiteness and $z\to0$ give $L\le\gamma L$ as $\eta\downarrow0$, so $L=0$. This argument concerns the two single-table algorithms. For the double estimator, conditioning on table 1 fixes its selected index $a^*$. If table 2 is independently unbiased for a vector $q$, then $\mathbb E[Q_2(S^\prime,a^*)\mid Q_1]=q(S^\prime,a^*)\le\max_a q(S^\prime,a)$. In contrast, a single noisy unbiased table has $\mathbb E[\max_a Q(S^\prime,a)]\ge\max_a\mathbb E[Q(S^\prime,a)]$, since its maximum dominates every entry. This explains the cross-table evaluation. Actual learned tables need not be independent.
