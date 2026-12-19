# CSC6129 · Week 3

## 7 | 4–7 | Definition | Finite MDP and Markov property | 状态要保留哪些信息

A finite Markov decision process has finitely many states and actions. Given the current state and action, the joint law of the next state and reward is independent of the earlier history. Here rewards are bounded and the kernel is time independent. For every feasible history $H_t$ ending in $s$, $\Pr(S_{t+1}=s^\prime,R_{t+1}=r\mid H_t,A_t=a)=p(s^\prime,r\mid s,a)$.

### 中文解释

**什么时候需要用状态描述问题？** 想象每轮从几台老虎机里选一台，拿到奖励后重新选择。只需学每个选项的平均即时奖励，这叫多臂老虎机问题（multi-armed bandit）。如果每轮能根据天气等线索选动作，而你选哪台机器都不会改变以后观察到的天气，这就是上下文老虎机（contextual bandit）。如果动作还会改变下一步能去哪里、能做什么，就要跟踪状态，这正是马尔可夫决策过程（Markov decision process，MDP）所描述的情形。回收机器人搜索能立刻收集罐子，也可能把电池耗尽。

描述一个有限 MDP，先列出状态集合 $\mathcal S$、每个状态的可选动作集合 $\mathcal A(s)$，再给出环境对下一状态和奖励的联合概率 $p(s',r\mid s,a)$，并选定用于计算回报的折扣 $\gamma$。例如游戏里 $\mathcal A(B)=\{\text{左},\text{右}\}$。题目也可以分别给出转到各状态的概率和相应的平均奖励。策略由智能体选择，同一套环境规则可以拿来评估很多种策略。

**马尔可夫性质（Markov property）** 要求当前状态保留预测下一步所需的历史信息。把从开局到现在的记录写作 $H_t=(S_0,A_0,R_1,S_1,\ldots,S_t)$。如果在 $S_t$ 做动作 $a$，即使再看完整段 $H_t$，对下一步落点和奖励的预测也应相同，即

$$
\Pr(S_{t+1}=s',R_{t+1}=r\mid H_t,A_t=a)
=p(s',r\mid S_t,a).
$$

这允许随机转移。如果知道位置仍无法预测运动方向，加入速度可能让状态更完整。有限 MDP 的状态和可选动作有限。课件假设奖励有界，转移规律不随时间改变。

**贯穿例题 · AI 补充。** 在路口 A，直走得 1 分并终止，右转得 1 分到 B。在 B，左转得 4 分、右转得 0 分，均终止。每处两动作等概率，折扣为 $0.5$。在 B 的期望回报为 2。A 的右转价值为 $1+0.5(2)=2$，与直走的 1 平均得 $1.5$。实际两次右转却只得到 1 分。这一区别会反复用到。

**读图。** 第 5 页先选 $A_t$，环境再一起给出 $R_{t+1},S_{t+1}$。$S_t$ 不一定包括全部历史，只需留住影响这个条件分布的信息。

### Proof

Fix a history ending in $s$ and action $a$. If all such histories give the same joint probabilities, call their common value $p(s',r\mid s,a)$. Averaging over histories conditional on $(s,a)$ leaves that number unchanged. Conversely, if the Markov identity holds for every feasible history, two histories ending in the same $(s,a)$ must give identical probabilities. A pair of histories with different probabilities therefore disproves the proposed state representation.

## 7 | 8–10 | Example | Joint transitions and the recycling robot | 从转移表算奖励

In a finite MDP with discrete rewards, the joint probabilities for each state–action pair sum to one. Marginalize over rewards to obtain a transition probability. Average rewards using the joint law or the corresponding conditional means.

### 中文解释

对固定的 $(s,a)$，所有落点和奖励组合的概率非负，合计为 1。只关心会去哪，就把同一落点的各个奖励分支概率相加，得到**转移概率** $p(s'\mid s,a)$。只关心眼前平均得几分，就用每个分支的概率乘上它的奖励并相加，得到**期望即时奖励** $r(s,a)$。写成公式就是

$$
p(s'\mid s,a)=\sum_r p(s',r\mid s,a),\qquad
r(s,a)=\sum_{s',r}r\,p(s',r\mid s,a).
$$

**读转移表时看清奖励列。** 机器人表中的 $r(s,a,s')$ 是知道落点后的条件期望奖励。限定落点后，只留下转到 $s'$ 的分支，并把它们的概率除以 $p(s'\mid s,a)$，使这些分支重新加起来为 1。因此对 $p(s'\mid s,a)>0$ 的落点有

$$
r(s,a,s')=\frac{\sum_r r\,p(s',r\mid s,a)}{p(s'\mid s,a)},\qquad
r(s,a)=\sum_{s':\,p(s'\mid s,a)>0}p(s'\mid s,a)r(s,a,s').
$$

机器人低电量搜索时，设 $\beta$ 是低电量搜索后仍保持低电量的概率，$r_s$ 是这条分支上搜索（search）的平均奖励。以概率 $1-\beta$ 耗尽电量并回到高电量，平均奖励为 $-3$。若 $\beta=0.5,r_s=3$，即时期望奖励是 0。仅凭条件均值，无法断言每次实际奖励只能取 $+3$ 或 $-3$。若题目另说分支奖励确定，才可直接把它当作观测值。

**回收机器人。** 记高低电量为 $h,l$，$r_s>r_w\ge0$，$\alpha,\beta\in[0,1]$。下表每个括号依次给出落点、概率、条件平均奖励。

| 状态与动作 | 可能结果 |
|---|---|
| $h$ 搜索 | $(h,\alpha,r_s)$ 或 $(l,1-\alpha,r_s)$ |
| $l$ 搜索 | $(l,\beta,r_s)$ 或 $(h,1-\beta,-3)$ |
| 任一电量等待 | $(s,1,r_w)$，电量不变 |
| $l$ 充电 | $(h,1,0)$ |

### Proof

The events indexed by reward are disjoint for a given successor. Adding their masses gives $p(s'\mid s,a)=\sum_r p(s',r\mid s,a)$. On each positive-mass branch divide the joint mass by this marginal, multiply by $r$ and sum. Multiplying the resulting conditional mean by the marginal and adding over successors gives $\sum_{s',r}r p(s',r\mid s,a)$. The low-battery search therefore has mean $\beta r_s-3(1-\beta)$.

## 7 | 11–17 | Result | Discounted returns and terminal states | 回报递推与终止状态

For a terminating episode set $G_T=0$. With bounded rewards and $0\le\gamma<1$ the infinite return converges absolutely. An undiscounted episodic return requires integrability. The return is $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}R_{k+1}=R_{t+1}+\gamma G_{t+1}$, taking $T=\infty$ for a continuing task.

### 中文解释

**奖励设计。** 下棋只奖励吃子，可能鼓励放弃获胜去吃子。用胜负得分定义目标后，具体走法交给策略学习。$\mathcal S^+$ 加入终点。把终点设成此后永远得零的吸收态，可统一有限与无限和。

**回报的通式。** 把一个回合的终点记作 $\bot$，到终点的时刻是 $T$，从那以后 $G_T=0$。从时刻 $t$ 开始，下面用 $k$ 依次枚举 $t,t+1,\ldots,T-1$ 各次动作。第一项的权重是 $\gamma^0=1$，第二项是 $\gamma$，第三项是 $\gamma^2$。把第一项单独提出，余下各项都有一个公因子 $\gamma$。

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}R_{k+1}
=R_{t+1}+\gamma G_{t+1}.
$$

- 进入终点得到的 $R_T$ 要计入，终点后续价值为 0。有限期望回报的回合任务可以用 $\gamma=1$。
- 没有自然终点的任务叫持续任务（continuing task），常取 $0\le\gamma<1$。设 $R_{\max}$ 是每一步奖励绝对值的统一上界。若 $\lvert R_t\rvert\le R_{\max}$，则 $\lvert G_t\rvert\le R_{\max}/(1-\gamma)$。这是因为把每个奖励的绝对值都换成 $R_{\max}$ 后，剩下的权重之和为 $1+\gamma+\gamma^2+\cdots=1/(1-\gamma)$。每步都得 1 且 $\gamma=0.9$ 时，回报为 10。
- 奖励设计决定优化目标。每步 $-1$ 直至逃出迷宫，在 $\gamma=1$ 时最大化期望回报等同于最小化期望步数。

**倒推示范。** 奖励依次为 $(-1,2,6,3,2)$，$\gamma=0.5$。从右往左算，$G_5=0$，$G_4=2$，$G_3=3+0.5(2)=4$，$G_2=6+0.5(4)=8$，$G_1=2+0.5(8)=6$，$G_0=-1+0.5(6)=2$。检查最后一步是否有 $G_4=R_5$。

### Derivation

Write $G_t=\sum_{j\ge0}\gamma^jR_{t+1+j}$, padding a terminated episode with zeros. Separating $j=0$ and shifting the remaining index gives $R_{t+1}+\gamma G_{t+1}$. For $|R_t|\le M$ and $\gamma<1$, the first $n$ absolute terms sum to at most $M(1-\gamma^n)/(1-\gamma)$, bounded by $M/(1-\gamma)$. At termination the empty tail is zero, while $R_T$ is still the first term of $G_{T-1}$. Backward substitution is therefore valid at every preceding step.

## 8 | 19–21 | Definition | Policies and value functions | 状态价值与动作价值

Under a stationary policy with integrable returns, $v_\pi(s)$ averages over the first action, whereas $q_\pi(s,a)$ fixes it. Both follow the same policy thereafter. In symbols, $v_\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]$ and $q_\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]$. Thus $v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$.

### 中文解释

**先分清第一步由谁选。** 平稳策略（stationary policy）对同一状态使用不随时间改变的动作分布，$\sum_a\pi(a\mid s)=1$。确定性策略把全部概率给一个动作，随机策略可以把概率分给多个动作。固定策略 $\pi$ 时，

$$
v_\pi(s)=\mathbb E_\pi[G_t\mid S_t=s],\qquad
q_\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
$$

$v$ 要对第一个动作取平均。$q$ 已经指定第一个动作，之后才按 $\pi$ 行动。于是

$$
v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a),\qquad
q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+\gamma v_\pi(s')].
$$

### Proof

Partition continuations at $s$ according to the first action. The conditional mean in group $a$ is $q_\pi(s,a)$ and its probability is $\pi(a\mid s)$. Adding weighted means yields $v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$. For a deterministic policy the single nonzero weight is one. A forced first action also defines $q_\pi$ for actions the policy would never select, by starting the process with that action.

## 8 | 22–27 | Result | Bellman expectation equations | 两条期望方程与备份树

A Bellman expectation backup averages the immediate reward plus discounted successor value over the kernel and over any action still to be drawn from the policy. For a fixed stationary policy with finite expected returns, $v_\pi(s)=\mathbb E_\pi[R+\gamma v_\pi(S^\prime)\mid s]$ and $q_\pi(s,a)=\mathbb E_\pi[R+\gamma q_\pi(S^\prime,A^\prime)\mid s,a]$. Both use zero continuation at termination.

### 中文解释

**从回报推贝尔曼期望方程（Bellman expectation equation）。** 它把一个状态的价值写成“这一步的奖励加下一状态的价值”的平均。这样只需看一步，后继价值会包含更远的将来。先拆 $G_t$，再用全期望公式，也就是先按每个动作算环境结果的条件平均，再按动作概率平均。给定下一状态后，Markov 性质和平稳策略使剩余期望回报等于 $v_\pi(s')$。

$$
\begin{aligned}
v_\pi(s)
&=\mathbb E_\pi[R_{t+1}+\gamma G_{t+1}\mid S_t=s]\\
&=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)
  [r+\gamma v_\pi(s')].
\end{aligned}
$$

把下一状态的 $v_\pi$ 再写成动作平均，就得到动作价值方程。

$$
q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)
\left[r+\gamma\sum_{a'}\pi(a'\mid s')q_\pi(s',a')\right].
$$

**图例。** 备份树的空心圆是状态，实心点是状态动作对。5×5 网格四方向等概率，撞墙得 $-1$ 且原地不动，普通移动得零。从 A 或 B 出发则无论动作分别得 10 或 5 并跳到 A′ 或 B′。例如 $v_\pi(A)=10+0.9v_\pi(A')$。第 26 页机器人固定高电量搜索、低电量等待，先解 $v_l=1+0.9v_l=10$，再解 $0.28v_h=3+0.18(10)$，得 $v_h=120/7$。

### Derivation

Condition on $s,a$ and then on $(s',r)$. Since the remaining process starts at $s'$ with the same stationary policy, its conditional mean is $v_\pi(s')$. Therefore $q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+\gamma v_\pi(s')]$. Averaging this expression over the initial action gives the state equation. For the action equation keep the initial action fixed and condition on the next action instead. Its distribution is $\pi(\cdot\mid s')$, so each continuation value becomes $\sum_{a'}\pi(a'\mid s')q_\pi(s',a')$. Terminal continuations contribute zero.

## 8 | 28–32 | Theorem | Bellman optimality and greedy policies | 最优方程与贪心策略

In a finite MDP with bounded rewards and $0\le\gamma<1$, the optimality equation has a unique bounded solution. A deterministic stationary policy greedy with respect to it is optimal from every state. In particular, $q_*(s,a)=\mathbb E[R+\gamma v_*(S^\prime)\mid s,a]$ and $v_*(s)=\max_a q_*(s,a)$.

### 中文解释

**转到最优控制。** Bellman 期望方程算给定策略的价值。若现在可以自己选策略，就在每个决策处选期望回报最高的动作，环境的随机结果仍按各自概率加权。$\max$ 返回最大的分数，$\arg\max$ 给出达到该分数的动作集合。挑其中一个动作就是贪心选择（greedy choice）。下标 $*$ 表示在允许的策略里取到的最优值，$\pi'$ 表示用来与 $\pi$ 比较的另一条策略。

策略 $\pi$ 至少和 $\pi'$ 一样好，要求对**每个**状态都有 $v_\pi(s)\ge v_{\pi'}(s)$。最优值定义为 $v_*(s)=\max_\pi v_\pi(s)$ 和 $q_*(s,a)=\max_\pi q_\pi(s,a)$。后者仍固定了第一步动作。由 $v_*(s)=\max_a q_*(s,a)$ 向下展开一层，得到

$$
\begin{aligned}
v_*(s)&=\max_a\sum_{s',r}p(s',r\mid s,a)[r+\gamma v_*(s')],\\
q_*(s,a)&=\sum_{s',r}p(s',r\mid s,a)
  [r+\gamma\max_{a'}q_*(s',a')].
\end{aligned}
$$

| 自查问题 | 应该怎么写 |
|---|---|
| 为什么 $v_*$ 的 $\max$ 在求和外面？ | 先选动作，再看到结果。不能预知这次随机转移后再选当前动作 |
| 为什么 $q_*$ 的 $\max$ 在求和里面？ | 当前动作已经固定。等看到 $s'$ 后，可以针对不同的 $s'$ 选不同的下一动作 |
| 已知 $v_*$ 怎么行动？ | 还需要模型，对每个动作做一步期望前瞻，再取 $\arg\max$ |
| 已知 $q_*$ 怎么行动？ | 直接取 $\arg\max_a q_*(s,a)$。$\max$ 返回数值，$\arg\max$ 返回达到该值的动作 |

**把两层求和读成一棵树。** 从路口 A 向下画两条动作分支。直走的分数是 $1+0.5(0)=1$，右转的分数是 $1+0.5v_\pi(B)=2$。这两个数已经各自算过环境层，本例两个落点都是确定的。退回 A 按策略各乘 $0.5$，得到 $v_\pi(A)=1.5$。如果某个动作有两种可能的落点，就先在该动作下把“分支概率 × 分支分数”相加。一条路径的权重等于先选该动作的概率乘以随后出现该结果的条件概率。

在课件的树图中，空心圆表示状态，在这里按策略取平均，画圆弧则取最大值。实心点表示已经选定的状态动作对，从这里向下总要按环境概率取平均。读上面四个方程时，看根节点是否已经选了动作，再看下一次轮到谁作决定，就能还原图。

有限折扣 MDP 存在确定性平稳最优策略。若并列，最优策略可以有多个，它们共享最优价值。**课件 Gridworld** 从 A 出发立刻得 10，经过总共 5 次转移回到 A，中间奖励全为 0。于是 $v_*(A)=10+\gamma^5v_*(A)$。当 $\gamma=0.9$ 时，$v_*(A)\approx24.419$。折扣指数按两次得奖之间的间隔数计算。

### Derivation

Define $B_V(s,a)=\mathbb E[R+\gamma V(S')\mid s,a]$ and $TV(s)=\max_a B_V(s,a)$. Each action score changes by at most $\gamma\|V-W\|_\infty$ when $V$ is replaced by $W$. The maximum changes by at most the largest such change, so this bound holds for $T$ as well. Successive differences of $T^k0$ are bounded by $\gamma^k\|T0\|_\infty$. The geometric tail tends to zero, giving a limit $u$. Continuity gives $Tu=u$, and two fixed points must have distance at most $\gamma$ times that distance, hence coincide.

For any action $u(s)\ge\mathbb E[R+\gamma u(S')\mid s,a]$. Repeated conditioning bounds every policy’s first $n$ discounted rewards plus $\gamma^n u(S_n)$ in expectation by $u(s)$. The tail vanishes. Choose one maximizing action in each state, possible by finiteness. All inequalities become equalities, so that stationary policy attains $u=v_*$. Fixing the first action gives $q_*(s,a)=B_u(s,a)$, and substituting $u(s')=\max_{a'}q_*(s',a')$ yields the action optimality equation.

## 9 | 34–38 | Algorithm | Iterative policy evaluation | 同步评估与原地更新

Given a known finite model, bounded rewards and a fixed stationary policy, a full evaluation sweep replaces each value by the policy average of its one-step scores. For $\gamma<1$, repeated sweeps converge to $v_\pi$.

### 中文解释

**已知环境规则，怎样把一次选择算成一个分数？** “模型”指能给出每个动作的结果概率和奖励的环境规则。固定策略求它的价值叫**预测**（prediction）或策略评估。寻找更好的策略叫**控制**（control）。动态规划（dynamic programming，DP）利用已知模型，把后续状态的估值代回当前状态，反复更新整张表。

设 $V$ 是手中的一张状态估值表。用 $B_V(s,a)$ 记在 $s$ 先做 $a$ 的一步分数。把每个可能的“即时奖励加折扣后的后继估值”按概率平均。公式是 $B_V(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+\gamma V(s')]$。下标 $k$ 是整张表已经更新的轮数，$V_k$ 是第 $k$ 轮的表。一轮可以包含许多状态的计算。策略改进时 $\pi'(s)$ 表示新策略在 $s$ 选的动作，$\in$ 表示它属于取到最大分数的动作集合。

| 方法 | 一轮具体做什么 | 什么时候停 |
|---|---|---|
| Policy evaluation 策略评估 | 固定 $\pi$，解线性方程，或反复令 $V_{k+1}(s)=\sum_a\pi(a\mid s)B_{V_k}(s,a)$ | 迭代时一轮最大改变量小于阈值，得到近似 $v_\pi$ |
| Policy improvement 策略改进 | 用评估结果令 $\pi'(s)\in\arg\max_a B_{v_\pi}(s,a)$ | 每个状态比较一遍动作 |
| Policy iteration（PI）策略迭代 | 评估当前策略，再同时改进所有状态。并列时保留当前动作 | 精确评估下，策略不变即可停止 |
| Value iteration（VI）价值迭代 | 每轮直接令 $V_{k+1}(s)=\max_a B_{V_k}(s,a)$ | 收敛或变化足够小时，从最终 $V$ 提取贪心策略 |

**怎样手算一轮？** 同步更新（synchronous）整轮只读旧表，原地更新（in-place）立刻使用刚写入的新值。从零开始做固定策略的 $k$ 轮同步评估，对应未来 $k$ 个奖励的期望折扣和。别把相邻两轮的最大变化量直接当成到真值的误差。

**课件里有两个不同的 Gridworld。** A 点循环来自 5×5 网格。第 37–38 页的 4×4 网格则有两个终点，每步得 $-1$，$\gamma=1$，撞墙留在原地。固定等概率随机策略，从全零开始同步评估，第一轮所有非终点都为 $-1$。第二轮，状态 1 的四个后继中只有一个是终点，所以 $V_2(1)=-1+(0-1-1-1)/4=-1.75$。状态 6 不邻接终点，故 $V_2(6)=-2$。如果另外画出最优走向，箭头指向按当前估值最划算的方向。上面手算的两轮始终在评估原来的等概率策略。

### 伪代码与代价

~~~text
Set terminal value to 0. Initialize other V.
Repeat a sweep with Δ = 0
  For each nonterminal s
    u ← V(s)
    V(s) ← policy average of E[R + γ V(S′) | s,a]
    Δ ← max(Δ, |u − V(s)|)
Until Δ < tolerance
Return V
~~~

上面是原地版本。同步版右侧全部读旧表。设 $N$ 个状态、每状态至多 $m$ 个动作、每动作至多 $b$ 个结果，一轮 $O(Nmb)$，价值表 $O(N)$，不计已给模型。第 37 页不折扣网格依靠终止性。

### Proof

For fixed policy, average $R+\gamma V(S')$ over actions and transitions. When $V=v_\pi$, separating the first reward from the remaining return leaves the same $v_\pi$. If the largest old error is $e$, averaging successor errors of magnitude at most $e$ gives new error at most $\gamma e$. This holds in place too, since entries already updated have errors no larger than $e$. After a full sweep the largest error is at most $\gamma e$, hence after $k$ sweeps at most $\gamma^k e_0$. With zero initialization, one synchronous sweep counts one reward. Appending the old $k$-reward estimate after a new first reward proves the $k+1$ interpretation by induction. A positive tolerance yields an approximation.

## 9 | 39–42 | Theorem | Policy improvement and policy iteration | 策略改进与停机

For a finite discounted MDP, any policy greedy with respect to the exact $v_\pi$ satisfies $v_{\pi'}\ge v_\pi$ in every state. With exact evaluation and retention of maximizing ties, deterministic policy iteration terminates at an optimal policy.

### 中文解释

**为什么策略能改进？** 把“从一张旧表算一张新表”这个操作记为 $T_\pi$，叫 Bellman 算子。在一个状态上的结果是 $(T_\pi V)(s)=\sum_a\pi(a\mid s)B_V(s,a)$。若整张表更新后数值原样返回，即 $T_\pi V=V$，就称 $V$ 是这个操作的**不动点**（fixed point）。策略的真实价值 $v_\pi$ 正好满足这个等式。在 $T_{\pi'}v_\pi$ 里，用旧策略的真值给动作打分，但按新策略选动作。新策略每次选最高分，所以

$$
(T_{\pi'}v_\pi)(s)=\max_a q_\pi(s,a)
\ge\sum_a\pi(a\mid s)q_\pi(s,a)=v_\pi(s).
$$

更新算子保持大小关系，因为转移概率和折扣都非负。反复代入得到 $v_\pi\le T_{\pi'}v_\pi\le T_{\pi'}^2v_\pi\le\cdots$。在有限折扣情形下，右边收敛到 $v_{\pi'}$，故每个状态都不会变差。若改进后原策略仍贪心，它的价值就满足最优方程。用带噪声的估计做贪心时，逐次改进的保证会失效。

在上面的 $T_{\pi'}^2 v_\pi$ 中，上标 2 表示把同一个更新操作连续做两次。

### 伪代码与代价

~~~text
Choose a deterministic policy
Repeat
  Evaluate it to get v
  At all states choose a maximizer of E[R + γ v(S′)]
  Keep the current action if tied
  Stop if unchanged. Otherwise replace the policy
~~~

一次改进 $O(Nmb)$。给定转移矩阵后，稠密线性方程直接求解通常需 $O(N^3)$ 时间、$O(N^2)$ 空间。若用 $k$ 轮评估，时间为 $O(kNmb)$，额外空间 $O(N)$。

### Proof

Write $T_{\pi'}V(s)$ for the expected $R+\gamma V(S')$ using $\pi'$ at $s$. The largest one-step score is at least its old policy average, so $T_{\pi'}v_\pi\ge v_\pi$. All continuation coefficients are nonnegative. Reapplying the operator preserves the inequality and gives an increasing sequence. After $n$ applications it equals the expected first $n$ discounted rewards under $\pi'$ plus $\gamma^n v_\pi(S_n)$ in expectation. The bounded tail vanishes, so the limit is $v_{\pi'}$. A change under the tie rule is strict somewhere, precluding a repeated policy. There are finitely many deterministic policies. At stability every action score is at most $v_\pi(s)$, so unrolling this upper bound along any alternative policy proves none can do better.

## 9 | 43–47 | Algorithm | Value iteration and generalized policy iteration | 价值迭代与 GPI

Value iteration combines greedy improvement with one evaluation backup. In a finite discounted MDP with bounded rewards it converges to the optimal value. Generalized policy iteration allows evaluation and improvement to interleave.

### 中文解释

在路口 A 直走得 1 并终止，右转得 1 到 B，B 可选 4 或 0 并终止，折扣 0.5。这个例子从全零表出发做**价值迭代**。第一轮在 B 比较 $4,0$，填入 $V_1(B)=4$。同一轮在 A 查旧表，右转只算出 $1+0.5V_0(B)=1$，与直走打平，故 $V_1(A)=1$。第二轮在 A 才能读到 4，得到 $V_2(A)=\max\{1,1+0.5(4)\}=3$。再算一轮仍是 $(3,4)$，这是最优 Bellman 更新的不动点。对应最优策略是在 A 右转、在 B 左转。开头算出的 $v_\pi(A)=1.5$ 评估的是抛硬币策略。

**课件机器人例子。** 用 $h,l$ 分别表示高、低电量，表中按 $(h,l)$ 排列价值，$v_h,v_l$ 是这两项的简写。在 $h$ 搜索得 3，下一状态以 $0.8/0.2$ 的概率为 $h/l$。在 $l$ 搜索的即时期望为 0，两种下一状态等概率。等待得 1 且状态不变，低电量充电得 0 并回到 $h$，$\gamma=0.9$。

- **策略迭代** 从两处都等待开始，价值 $(10,10)$。在 $h$ 搜索得分 $3+0.9(10)=12$，于是改成高电量搜索、低电量等待。重新解 $v_l=1+0.9v_l$ 与 $v_h=3+0.9(0.8v_h+0.2v_l)$，得 $(17.143,10)$。此时 $l$ 的搜索、等待、充电得分约为 $12.214,10,15.429$，所以改为充电。再解 $v_l=0.9v_h$ 配合高电量方程，得 $(25.424,22.881)$，重新比较后策略稳定。
- **价值迭代** 从 $(0,0)$ 开始，第一轮得 $(3,1)$。第二轮 $l$ 的三个候选值为 $0.9(3+1)/2=1.8$、$1+0.9(1)=1.9$、$0.9(3)=2.7$，选择充电。$h$ 的新值是 $3+0.9[0.8(3)+0.2(1)]=5.34$。同步更新时，算充电得分只能用旧的 3。

**GPI（Generalized Policy Iteration）** 描述评估与改进相互交替的过程。策略变了，价值需要跟着重算。价值变了，贪心动作也可能改变。PI 对当前策略做充分评估，VI 把一次贪心选择和一次更新合在一起，这两种交替方式以后也可以用采样实现。

### 伪代码与代价

~~~text
Start with V and V(terminal) = 0
Repeat
  For each s compute W(s) ← max over a of E[R + γ V(S′)]
  Δ ← maximum absolute difference of W and V
  V ← W
Until Δ < tolerance
Return greedy actions recomputed from V
~~~

同步版每轮 $O(Nmb)$ 时间、$O(N)$ 工作空间。在课件的机器人例子中，第 3 轮高电量 $3+0.9[0.8(5.34)+0.2(2.7)]=7.3308$，低电量 $0.9(5.34)=4.806$。

### Derivation

A policy greedy in $V$ selects a maximizing one-step score, hence evaluating it for one step gives exactly $TV=\max_a\mathbb E[R+\gamma V(S')\mid s,a]$. Each expectation and then its maximum change by at most $\gamma\|V-W\|_\infty$. Thus successive sweep differences decrease geometrically and their tail is summable. The limit $u$ satisfies $Tu=u$. Following a greedy policy yields equality in $u(s)\ge\mathbb E[R+\gamma u(S')\mid s,a]$ at every step. Summing with discounts cancels all intermediate values, and the final bounded tail tends to zero. Thus $u$ dominates every policy and is attained by a greedy one. From $\|V-u\|\le\|V-TV\|+\gamma\|V-u\|$, a synchronous residual of $\Delta$ bounds the old sup error by $\Delta/(1-\gamma)$.
