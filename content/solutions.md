# 作业参考解答与复核

## A1.1(a) | 08,09 | W3 20–26、39

先看题目指定的两个动作。它们决定的是 $v_{\pi_0}$。算出这两个值后，再分别尝试每个首动作，并在下一状态回到 $\pi_0$。这样得到的四个分数才可用于同一轮改进。

### Solution

Under $\pi_0$, solving the Bellman expectation equations gives

$$
v_{\pi_0}(A)=1+\tfrac34 v_{\pi_0}(A),\quad
v_{\pi_0}(B)=\tfrac34 v_{\pi_0}(A)
\qquad\Longrightarrow\qquad (v_{\pi_0}(A),v_{\pi_0}(B))=(4,3).
$$

For each action, $q_{\pi_0}(s,a)=r(s,a)+\tfrac34 v_{\pi_0}(s')$, so

$$q_{\pi_0}(A,\text{stay})=1+\tfrac34(4)=4,\quad q_{\pi_0}(A,\text{invest})=\tfrac34(3)=\tfrac94.$$
$$q_{\pi_0}(B,\text{operate})=2+\tfrac34(3)=\tfrac{17}4,\quad q_{\pi_0}(B,\text{reset})=\tfrac34(4)=3.$$

The larger score in each state gives $\pi_1(A)=\text{stay}$ and $\pi_1(B)=\text{operate}$.

### Final

$v_{\pi_0}=(4,3)$，$\pi_1=(\text{stay},\text{operate})$。

## A1.1(b) | 09 | W3 40–42

改进后，A 和 B 都在做自循环，所以两个价值能单独解。每次换策略后都要重新评估，直到两处同时不再改变，才能确认已经最优。

### Solution

Under $\pi_1$, both states self-loop. Solving $v_{\pi_1}(A)=1+\tfrac34 v_{\pi_1}(A)$
and $v_{\pi_1}(B)=2+\tfrac34 v_{\pi_1}(B)$ gives $(v_{\pi_1}(A),v_{\pi_1}(B))=(4,8)$.
The four one-step scores are shown in the first numerical column below. They give
$\pi_2(A)=\text{invest}$ and $\pi_2(B)=\text{operate}$.
Under $\pi_2$, $v_{\pi_2}(B)=8$ and $v_{\pi_2}(A)=\tfrac34(8)=6$.

| Pair | $q_{\pi_1}$ | $q_{\pi_2}$ |
|---|---|---|
| $A$, stay | $4$ | $11/2$ |
| $A$, invest | $6$ | $6$ |
| $B$, operate | $8$ | $8$ |
| $B$, reset | $3$ | $9/2$ |

The second numerical column gives $\pi_3=\pi_2$. By policy improvement,
$\pi_*=\pi_2$ with $(v_*(A),v_*(B))=(6,8)$.

### Final

$\pi_*=(\text{invest},\text{operate})$，$v_*=(6,8)$。

## A1.1(c) | 09 | W3 39–41

题目要求对所有近似值都成立。把最优动作减去另一个动作，写成 $e_B-e_A$ 的函数。两个误差可以反向取到边界，所以既要检查最坏情况，也要说明边界真的可以达到。唯一最优要求严格大于零。

### Solution

Write $V(A)=4+e_A$ and $V(B)=8+e_B$, with $|e_A|,|e_B|\le\varepsilon$.
The score of the optimal action minus the other score in each state is

$$
\begin{aligned}
\Delta_A&=\tfrac34V(B)-[1+\tfrac34 V(A)]
          =2+\tfrac34(e_B-e_A),\\
\Delta_B&=2+\tfrac34V(B)-\tfrac34V(A)
          =5+\tfrac34(e_B-e_A).
\end{aligned}
$$

Both gaps are minimized at the admissible pair $e_A=\varepsilon$, $e_B=-\varepsilon$.
Their minima are $2-\tfrac32\varepsilon$ and $5-\tfrac32\varepsilon$.
Strict positivity of both minima is equivalent to $\boxed{0\le\varepsilon<\tfrac43}$.
At $\varepsilon=\tfrac43$, the two actions tie in $A$ for this pair. For larger
$\varepsilon$, stay has the higher score in $A$ for the minimizing pair.

### Final

$0\le\varepsilon<4/3$，等号会导致 A 平局。

## A1.1(d) | 09 | W3 35–38

两个状态都在自循环，每轮用上一次的数再乘 $3/4$。从全零展开为有限等比和。B 的误差较大，用它检查前一问的严格门槛，再对相邻两个整数验算。

### Solution

For $\pi_1$, the sweeps satisfy $V_{k+1}(A)=1+\tfrac34 V_k(A)$ and
$V_{k+1}(B)=2+\tfrac34 V_k(B)$. Summing the geometric series from $V_0=0$ gives

$$
V_k(A)=4[1-(\tfrac34)^k],\qquad V_k(B)=8[1-(\tfrac34)^k],\qquad
\|V_k-v_{\pi_1}\|_\infty=8(\tfrac34)^k .
$$

The error decreases strictly with $k$. At $k=6$ it equals $\tfrac{729}{512}>\tfrac43$,
and at $k=7$ it equals $\tfrac{2187}{2048}<\tfrac43$. Thus the smallest $k$ is $\boxed{7}$.

### Final

$V_k=(4,8)[1-(3/4)^k]$，最小 $k=7$。

## A1.2(a) | 07,10 | W3 13–16、W4–5 12–14

先区分走完链和走完且中奖。完成概率只取决于动作。目标策略不会退出，所以一旦在轨迹里看到 Quit，整条轨迹的权重就是零。

### Solution

Under $\pi$, the episode always completes, and its only possibly nonzero reward
is $Z$. Since $\gamma=1$, $v_\pi(s_0)=\mathbb E[Z]=\theta$. Under $b$, completion requires
$H$ independent Continue choices, so its probability is $p^H=q$. For a completed
chain, the weight is $\rho_i=(1/p)^H=1/q$, regardless of $Z$. For an episode that
quits, the Quit factor has numerator $\pi(\text{Quit}\mid s)=0$, so $\rho_i=0$.

### Final

$v_\pi=\theta$，完成概率 $q=p^H$，完成权重 $1/q$，退出权重 0。

## A1.2(b) | 10 | W4–5 13–14

令单样本 $X=\rho G$。只有走完且中奖时它才非零，能直接写出两个矩。独立样本的均值把方差缩小到原来的 $1/n$，再检查是否还要加偏差平方。

### Solution

Let $X_i=\rho_iG_i$. It equals $1/q$ when the chain completes and $Z=1$, which
has probability $q\theta$ by independence. It equals zero otherwise. Thus

$$
\mathbb E_b[X_i]=\tfrac1q(q\theta)=\theta,\qquad
\mathbb E_b[X_i^2]=\tfrac1{q^2}(q\theta)=\tfrac{\theta}{q}.
$$

The mean of the $n$ independent $X_i$ is unbiased for $\theta$. Its MSE equals
its variance, $\operatorname{Var}_b(X_i)/n$. Therefore,

$$
\mathbb E_b[\widehat V_{\mathrm O}]=\theta,\qquad
\operatorname{MSE}_b(\widehat V_{\mathrm O})=\frac{\theta/q-\theta^2}{n}.
$$

### Final

均值 $\theta$，均方误差 $(\theta/q-\theta^2)/n$。

## A1.2(c) | 10 | W4–5 12–14

没乘权重的平均回报估计的是 $v_b$。先求一次回报为 1 的概率，再把目标换成 $v_\pi$ 算偏差。两种估计的方差都随 $n$ 缩小，固定偏差平方决定了何时反超。

### Solution

$G_i$ is Bernoulli with success probability $q\theta$, since a return of $1$
requires both completion and $Z=1$. Consequently,

$$
\begin{aligned}
\mathbb E_b[\widehat V_{\mathrm N}] &= q\theta = v_b(s_0),\\
\operatorname{Bias}_b(\widehat V_{\mathrm N}) &= q\theta-\theta=-(1-q)\theta,\\
\operatorname{MSE}_b(\widehat V_{\mathrm N}) &= \frac{q\theta(1-q\theta)}{n}+(1-q)^2\theta^2.
\end{aligned}
$$

For $H=2$ and $p=\theta=\tfrac12$, we have $q=\tfrac14$. Then

$$
\operatorname{MSE}_b(\widehat V_{\mathrm O})=\tfrac{7}{4n},\qquad
\operatorname{MSE}_b(\widehat V_{\mathrm N})=\tfrac{7}{64n}+\tfrac{9}{64}.
$$

At $n=1$, the MSEs are $\tfrac74$ and $\tfrac14$, respectively. Multiplying
the strict comparison by $64n$ gives $112<7+9n$, or $n>\tfrac{35}{3}$.
The smallest integer is $\boxed{12}$.

**Ungraded reflection.**
Here $X_i=G_i/q$, so importance sampling multiplies the variance by $1/q^2$.
For small $n$, the naive estimator's lower variance can outweigh its squared
bias. Both variance terms decay as $1/n$, and the naive estimator retains the
squared bias $(1-q)^2\theta^2$.

### Final

偏差 $-(1-q)\theta$。$n=1$ 时两者 MSE 为 $7/4,1/4$。从 $n=12$ 起普通 IS 严格更好。

## A1.2(d) | 12 | W4–5 24–25、29–31、34–36

先抄下同一个旧值。Sarsa 查实际抽中的 Quit，Expected Sarsa 按行为策略给两动作加权，Q-learning 查较大值。每个目标各自和旧值取平均，不能把前一种算法的结果传给下一种。

### Solution

For each target $Y$, the updated estimate is $\tfrac14+\tfrac12(Y-\tfrac14)$,
starting from the same $\tfrac14$. The immediate reward is $0$ and $\gamma=1$.

| Method | Target $Y$ | Updated $Q(s_0,\text{Continue})$ |
|---|---|---|
| Sarsa | $Q(s_1,\text{Quit})=0$ | $1/8$ |
| Expected Sarsa | $(1/2)(1/2)+(1/2)(0)=1/4$ | $1/4$ |
| Q-learning | $\max\{1/2,0\}=1/2$ | $3/8$ |

Sarsa uses the sampled action Quit, Expected Sarsa averages over the
behavior policy $b$, and Q-learning uses the greedy action Continue.

### Final

按 Sarsa、Expected Sarsa、Q-learning 顺序，目标为 $(0,1/4,1/2)$，新值为 $(1/8,1/4,3/8)$。

## A1.3(a) | 13 | W6 5–9、12–13

两处最终都拿到同一个奖励。独热向量让两个预测能单独选权重。共享标量时先看 $w=1$ 和 $2w=1$ 能否同时成立，再列出两个误差平方的平均。

### Solution

The return from $B$ is $1$, and the return from $A$ is $0+1=1$ since $\gamma=1$.
Thus $v_\pi(A)=v_\pi(B)=1$. For the two-dimensional approximation, take

$$
\boldsymbol{\phi}(A)=(1,0)^\top,\qquad \boldsymbol{\phi}(B)=(0,1)^\top,\qquad
\boldsymbol{\theta}=(1,1)^\top .
$$

These features select separate coordinates of $\boldsymbol{\theta}$, so both predictions
equal $1$. With the scalar feature map, exact prediction would require both
$w=1$ and $2w=1$, which is impossible. The value error is

$$
\mathrm{VE}(w)=\tfrac12(1-w)^2+\tfrac12(1-2w)^2.
$$

### Final

真值均为 1。独热可精确表示，共享标量无法同时满足 $w=1$ 和 $2w=1$。

## A1.3(b) | 13 | W6 12–17

先对真实 VE 求导找最优点，再用两个状态的完整回报分别算更新方向。用同一组状态概率平均后，看方向的零点是否与极小点一致。

### Solution

$\mathrm{VE}'(w)=(w-1)+2(2w-1)=5w-3$ and $\mathrm{VE}''(w)=5>0$,
so $w_{\mathrm{MC}}=\tfrac35$ is the unique minimizer. The minimum error is

$$
\mathrm{VE}(\tfrac35)=\tfrac12(\tfrac25)^2+\tfrac12(-\tfrac15)^2=\tfrac1{10}.
$$

The complete return is $G=1$ from either sampled state. Averaging the Monte Carlo
update directions with $\mu(A)=\mu(B)=\tfrac12$ gives

$$
\overline h_{\mathrm{MC}}(w)=\tfrac12(1-w)(1)+\tfrac12(1-2w)(2)
=\tfrac{3-5w}{2}.
$$

Its only zero is $\tfrac35$, so the mean-update fixed point equals $w_{\mathrm{MC}}$.

### Final

$w_{\rm MC}=3/5$，最小 VE 为 $1/10$，与 MC 均值不动点一致。

## A1.3(c) | 14 | W6 21–27

A 的目标是 B 的预测，B 的目标是终止奖励。分别算 $\delta x$ 并等权平均。找到平均方向的零点后，代入真实 VE 及其导数，检查它是否真的让误差最小。

### Solution

The TD errors are $\delta(w,A)=0+2w-w=w$ and $\delta(w,B)=1+0-2w=1-2w$.
Using the current-state features in the semi-gradient update gives

$$
\overline h_{\mathrm{TD}}(w)=\tfrac12 w(1)+\tfrac12(1-2w)(2)
=\tfrac{2-3w}{2}.
$$

Setting this direction to zero yields $w_{\mathrm{TD}}=\tfrac23$. At this weight,

$$
\mathrm{VE}(\tfrac23)=\tfrac12(\tfrac13)^2+\tfrac12(-\tfrac13)^2
=\tfrac19>\tfrac1{10},\qquad
\mathrm{VE}'(\tfrac23)=5(\tfrac23)-3=\tfrac13.
$$

The nonzero derivative rules out $w_{\mathrm{TD}}$ as a minimizer of $\mathrm{VE}$.

### Final

$w_{\rm TD}=2/3$，VE 为 $1/9$，导数 $1/3$，未达到最小值。

## A1.3(d) | 14 | W6 21–24

这次要对整个平方残差求导，连下一状态预测也随 $w$ 变化。把两个特征的差保留下来，然后比较完整梯度、半梯度和真实 VE 的三个解。

### Solution

Since $\partial\delta/\partial w=x(S')-x(S)$, the sampled negative gradient is

$$
-\frac{\partial}{\partial w}\bigl[\tfrac12\delta(w,S)^2\bigr]
=\delta(w,S)[x(S)-x(S')].
$$

This gives $-w$ at $A$ and $2(1-2w)$ at $B$. The objective and the average
of these two directions are

$$
J(w)=\tfrac14[w^2+(1-2w)^2],\qquad
-J'(w)=\tfrac12(-w)+\tfrac12[2(1-2w)]=\tfrac{2-5w}{2}.
$$

Solving $J'(w)=0$ gives $w_J=\tfrac25$, the unique minimizer since $J''(w)=\tfrac52>0$.
The three weights satisfy $w_J=\tfrac25<w_{\mathrm{MC}}=\tfrac35<w_{\mathrm{TD}}=\tfrac23$.
Semi-gradient TD holds the bootstrap target fixed and omits its derivative
$x(S')$. The residual objective $J$ measures errors against the one-step
targets, which depend on $w$ at $A$. The value error $\mathrm{VE}$ uses the
fixed true value $1$ at both states. Here $\mathrm{VE}(w_J)=\tfrac15>\tfrac1{10}$,
so minimizing $J$ yields a larger value error.

### Final

$w_J=2/5<w_{\rm MC}=3/5<w_{\rm TD}=2/3$。

## A2.1(a) | 16 | W7 12–17、19–22

先求 $p'=p(1-p)$。对两个动作的概率取对数后，分母分别是 $p$ 和 $1-p$。再用两条路径的真实回报直接求目标导数，作为后面估计量的对照。

### Solution

Differentiating $p=e^\theta/(1+e^\theta)$ gives $p'=p(1-p)$. Hence the two scores are

$$
\partial_\theta\log\pi_\theta(R\mid s)=\frac{p'}{p}=1-p,
  \qquad
  \partial_\theta\log\pi_\theta(L\mid s)=\frac{-p'}{1-p}=-p.
$$

The returns are $3$ after $R$ and $1$ after $L$, so
$J(\theta)=3p+(1-p)=1+2p$ and $J'(\theta)=2p(1-p)$.

### Final

两分数为 $1-p,-p$，$J=1+2p$，$J'=2p(1-p)$。

## A2.1(b) | 17 | W7 29–34

两种动作各产生一个样本梯度，先保留一般的 $p$ 求均值。再代入等概率，把两种基线下样本值的离散程度作比较。

### Solution

Weighting the two possible updates by their action probabilities gives

$$
\mathbb E[g_b]=p(3-b)(1-p)+(1-p)(1-b)(-p)
         =p(1-p)\big[(3-b)-(1-b)\big]=2p(1-p).
$$

Thus every fixed action-independent baseline gives the same mean $J'(\theta)$.
At $p=1/2$ the two actions are equally likely and the mean is $1/2$.
With $b=0$ the updates are $3/2$ and $-1/2$, each one unit from the mean,
so $\operatorname{Var}(g_0)=1$. With $b=2$ both updates equal $1/2$, so $\operatorname{Var}(g_2)=0$.

### Final

均值 $2p(1-p)$。$p=1/2$ 时方差分别为 $1,0$。

## A2.1(c) | 19 | W8 9–11

当前状态估值对两个动作相同，在期望中会消掉。剩下的是两个后继估值的差，先与真实回报差比较，再判断这项误差能否把方向反过来。

### Solution

The first reward is zero, so the TD error is $3+e_v-b$ after $R$ and
$1+e_u-b$ after $L$. Using the scores from part (a) gives

$$
\begin{aligned}
  \mathbb E[g_{\mathrm{AC}}]
    &=p(3+e_v-b)(1-p)+(1-p)(1+e_u-b)(-p)\\
    &=p(1-p)(2+e_v-e_u),\\
  \mathbb E[g_{\mathrm{AC}}]-J'(\theta)&=p(1-p)(e_v-e_u).
\end{aligned}
$$

Since $p(1-p)>0$, the expected update is positive exactly when $e_u-e_v<2$.
For $V(u)=4$ and $V(v)=2$, we have $e_u=3$ and $e_v=-1$, giving
$\mathbb E[g_{\mathrm{AC}}]=-2p(1-p)<0$.

### Final

偏差为 $p(1-p)(e_v-e_u)$。方向为正当且仅当 $e_u-e_v<2$，指定数值下为负。

## A2.1(d) | 19 | W8 12–15

先用旧的两个估值计算一次 TD 误差并记下。演员乘上实际动作的对数概率梯度，评论家直接修正当前状态。两次更新都读取同一个误差。

### Solution

At $\theta=0$, $p=1/2$ and the score for the observed $R$ is $1/2$.
The pre-update error is $\delta=0+V(v)-V(s)=2-1=1$. Applying it to both updates gives

$$
\theta^+=0+\tfrac12(1)(\tfrac12)=\tfrac14,\qquad
  V^+(s)=1+\tfrac12(1)=\tfrac32.
$$

The probability of $R$ increases from $1/2$ to $e^{1/4}/(1+e^{1/4})$.

### Final

$\theta^+=1/4$，$V^+(s)=3/2$，选择 R 的概率上升。

## A2.2(a) | 21,24 | W8 30、35–36，W9 29

按题目给的递推式从终点倒推。最后一步没有后续优势，先算它，再把一半带回第一步。每个优势加上对应的旧价值就是该步的评论家目标。

### Solution

The TD errors are $\delta_0=0+2-1=1$ and $\delta_1=1+0-2=-1$.
Starting at the terminal value $\widehat A_2=0$ and working backward gives

$$
\widehat A_1=-1+\tfrac12(0)=-1,\qquad
  \widehat A_0=1+\tfrac12(-1)=\tfrac12.
$$

Adding each advantage to its frozen state value gives the targets
$y_0=1+\tfrac12=\tfrac32$ and $y_1=2-1=1$.

### Final

$(\hat A_0,\hat A_1)=(1/2,-1)$，$(y_0,y_1)=(3/2,1)$。

## A2.2(b) | 21 | W8 33–34

把比率轴按 $4/5$ 和 $6/5$ 切成三段。对每段比较原乘积和裁剪乘积。负优势会反转大小关系，因此每种符号都只留下一个有效折点。

### Solution

For $A>0$, the minimum selects the smaller ratio. For $A<0$, multiplication
by $A$ reverses the order, so the minimum selects the larger ratio. Hence, for $r>0$,

| Advantage | Ratio | $\ell(r,A)$ | $\partial\ell/\partial r$ |
|---|---|---|---|
| $A>0$ | $r<6/5$ | $rA$ | $A$ |
| $A>0$ | $r>6/5$ | $(6/5)A$ | $0$ |
| $A<0$ | $r<4/5$ | $(4/5)A$ | $0$ |
| $A<0$ | $r>4/5$ | $rA$ | $A$ |

At the active threshold the two values coincide, giving $(6/5)A$ for positive and $(4/5)A$ for negative advantage.

The derivative is undefined at $r=6/5$ for $A>0$ and at $r=4/5$ for $A<0$.

### Final

正优势取 $A\min(r,6/5)$，负优势取 $A\max(r,4/5)$，斜段导数 $A$，平台为 0。

## A2.2(c) | 21 | W8 31–34

分子用实际记录的动作概率，第二步记录的是 L。逐行算两个乘积，取较小值，再把同一候选的两行平均。这样不会把两种策略或两个时刻混在一起。

### Solution

Each ratio is twice the candidate probability of the recorded action because
the old probability is $1/2$. The last column takes the smaller of the two products.

| Candidate | $t$ | $r_t$ | $r_t\widehat A_t$ | $\operatorname{clip}(r_t,4/5,6/5)\widehat A_t$ | $\ell(r_t,\widehat A_t)$ |
|---|---|---|---|---|---|
| I | 0 | $3/2$ | $3/4$ | $3/5$ | $3/5$ |
| I | 1 | $1/2$ | $-1/2$ | $-4/5$ | $-4/5$ |
| II | 0 | $1/2$ | $1/4$ | $2/5$ | $1/4$ |
| II | 1 | $3/2$ | $-3/2$ | $-6/5$ | $-3/2$ |

Averaging the last column gives $L^{\mathrm{clip}}_{\mathrm I}=(3/5-4/5)/2=-1/10$
and $L^{\mathrm{clip}}_{\mathrm{II}}=(1/4-3/2)/2=-5/8$. Candidate I has the larger objective.

### Final

I 为 $-1/10$，II 为 $-5/8$，选 I。

## A2.2(d) | 21,16 | W8 32–34，W7 19–20

两步共用一个参数，第一步比率随 $p$ 增大，第二步随 $p$ 减小。分别解进入平台的条件，分段相加。对参数求导时还要乘 $p(1-p)$。

### Solution

The recorded actions are $R$ then $L$, so $r_0=2p$ and $r_1=2(1-p)$.
The positive-advantage term reaches its cap when $2p=6/5$, at the same
$p$ where the negative-advantage term reaches its plateau, $2(1-p)=4/5$.
Using parts (a) and (b) yields

$$
L^{\mathrm{clip}}(p)=\tfrac12\big[\min\{p,3/5\}-\max\{2(1-p),4/5\}\big]
 =\begin{cases}
   \tfrac32p-1 & 0<p<3/5,\\
   -1/10 & 3/5\le p<1.
  \end{cases}
$$

At $\theta=0$, $p=1/2$ is on the rising branch, so
$\left.dL^{\mathrm{clip}}/d\theta\right|_0=\tfrac32p(1-p)|_{p=1/2}=3/8$.
The maximum is $-1/10$, attained by every $p\in[3/5,1)$.

### Final

$L^{\rm clip}=\min(3p/2-1,-1/10)$，初始导数 $3/8$，最优 $p\in[3/5,1)$。

## A2.3(a) | 23 | W9 17–20

先把两分数的差写成一个变量。对负对数似然求导后，再分别乘上分差对胜者和负者的导数。因此两个偏导大小相等、符号相反。

### Solution

Write $z=r_w-r_l$. For the observed preference, the negative log-likelihood is

$$
\ell_{\mathrm{RM}}(r_w,r_l)=-\log\sigma(r_w-r_l)=\log(1+e^{r_l-r_w}).
$$

Since $\sigma'(z)=\sigma(z)(1-\sigma(z))$, differentiating $-\log\sigma(z)$
gives $\sigma(z)-1$. The derivatives of $z$ with respect to $r_w$ and $r_l$
have opposite signs, giving

$$
\frac{\partial\ell_{\mathrm{RM}}}{\partial r_w}=\sigma(z)-1,\qquad
  \frac{\partial\ell_{\mathrm{RM}}}{\partial r_l}=1-\sigma(z).
$$

At $(r_w,r_l)=(\log 3,0)$, $P(y_w\succ y_l\mid x)=3/4$,
$\ell_{\mathrm{RM}}=\log(4/3)$, and the two derivatives are $-1/4$ and $1/4$, respectively.

### Final

概率 $3/4$，损失 $\log(4/3)$，偏导 $-1/4,+1/4$。

## A2.3(b) | 23 | W9 18–20

把两种偏好方向按软标签加权。损失的一阶导数等于预测概率减目标概率，令它等于零，再用严格正的二阶导数确认唯一性。

### Solution

The two loss terms have derivatives $\sigma(z)-1$ for $-\log\sigma(z)$ and
$\sigma(z)$ for $-\log\sigma(-z)$. Weighting them by their target probabilities gives

$$
\frac{d\ell_{\mathrm{RM}}^\varepsilon}{dz}
  =(1-\varepsilon)(\sigma(z)-1)+\varepsilon\sigma(z)
  =\sigma(z)-(1-\varepsilon).
$$

The derivative vanishes when $\sigma(z)=1-\varepsilon$. Solving for the odds gives
$e^{z}=(1-\varepsilon)/\varepsilon$, so
$z^*=\log((1-\varepsilon)/\varepsilon)$.
The second derivative $\sigma(z)(1-\sigma(z))$ is strictly positive for every
finite $z$, making this the unique global minimum.

### Final

导数 $\sigma(z)-(1-\varepsilon)$，$z^*=\log((1-\varepsilon)/\varepsilon)$。

## A2.3(c) | 24,25 | W9 23–24，W10 7–13

两条回答共享同一个提示，作差时常数项消失。把上一问对分差的导数乘以分差对策略参数的梯度。参考概率固定，求导时只留下当前策略。

### Solution

Subtracting the two reward scores cancels the common $c(x)$, leaving

$$
z_\theta=\beta\left[
   \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
  -\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
 \right].
$$

With the reference policy fixed, only the two current-policy terms depend on
$\theta$. By the chain rule and part (b), with $P_\theta=\sigma(z_\theta)$,

$$
\nabla_\theta\ell_{\mathrm{DPO}}^\varepsilon
 =\beta\big[P_\theta-(1-\varepsilon)\big]
   \big[\nabla_\theta\log\pi_\theta(y_w\mid x)
     -\nabla_\theta\log\pi_\theta(y_l\mid x)\big].
$$

### Final

梯度为 $\beta(P_\theta-1+\varepsilon)(\nabla\log\pi_w-\nabla\log\pi_l)$。

## A2.3(d) | 25 | W10 10–14

先将两个策略各自的胜负概率相除，再取相对比的对数。当前胜率与软标签目标的差决定梯度符号，最后按梯度下降检查参数和胜率的方向。

### Solution

The policy odds are $e^\theta$ and the reference odds are $(1/4)/(3/4)=1/3$.
Since $\beta=1$, their log ratio is $z_\theta=\theta+\log 3$. Thus
$z_0=\log 3$, $P_0=3/4$, and $dz_\theta/d\theta=1$. Using the soft target gives

$$
\begin{aligned}
 \ell_{\mathrm{DPO}}^\varepsilon(0)
   &=-\tfrac23\log(\tfrac34)-\tfrac13\log(\tfrac14)
     =\log 4-\tfrac23\log 3,\\
 \left.\frac{d\ell_{\mathrm{DPO}}^\varepsilon}{d\theta}\right|_{\theta=0}
   &=(\tfrac34-\tfrac23)\cdot 1=\tfrac1{12},\qquad
 \theta^+=0-\tfrac12\cdot\tfrac1{12}=-\tfrac1{24}.
\end{aligned}
$$

The model initially predicts $3/4$ for the preferred response to win, above
the target $2/3$. The step reduces the margin, so the predicted preference
probability decreases to $\sigma(\log 3-1/24)$.

### Final

$z_0=\log3$，$P_0=3/4$，损失 $\log4-\tfrac23\log3$，导数 $1/12$，$\theta^+=-1/24$，偏好概率降低。
