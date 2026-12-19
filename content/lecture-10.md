# CSC6129 · Week 10

## 25 | 4–8 | Theorem | KL-regularized optimal policy | 带约束的最优分布

For a finite response set, positive reference probabilities $q_y$, finite rewards and $\beta>0$, the unique maximizer of expected reward minus $\beta D_{\rm KL}(\pi\Vert q)$ is $\pi_y^*=q_y e^{r_y/\beta}/Z$, with $Z=\sum_y q_y e^{r_y/\beta}$.

### 中文解释

**手里只有胜负记录，能不能用它直接训练生成回答的策略？** 直接偏好优化（DPO）先从一个反向问题入手。假如奖励已知，怎样给回答分配概率才能最大化“平均奖励减 KL 代价”？解出这个分布后，就能从“当前策略与参考策略给这条回答的概率”反推出一个分数。这叫**隐式奖励**。把两条回答的分数送入 Bradley–Terry 偏好模型，就能直接用人的胜负标签调策略参数。

固定 prompt $x$，简记 $\pi_y=\pi(y\mid x),q_y=\pi_{\mathrm{ref}}(y\mid x)>0,r_y=r(x,y)$。这里的 $y$ 遍历该提示的可能回答。要选择的是整组 $\pi_y$，它们须非负且加起来为 1。引入一个只为处理约束而设的未知数 $\eta$（拉格朗日乘子），将 $\eta(\sum_y\pi_y-1)$ 加到原目标，得到辅助函数 $\mathcal L$。在满足约束的分布上，这一项等于零。

$$
\mathcal L=\sum_y\pi_y r_y-\beta\sum_y\pi_y\log\frac{\pi_y}{q_y}
+\eta\left(\sum_y\pi_y-1\right).
$$

对 $\pi_y$ 求偏导时，将 $q_y$ 看作常数。用乘积法则，$\frac{\partial}{\partial\pi_y}[\pi_y\log(\pi_y/q_y)]=\log(\pi_y/q_y)+\pi_y(1/\pi_y)=\log(\pi_y/q_y)+1$。令导数为零。

$$
r_y-\beta\left(\log\frac{\pi_y}{q_y}+1\right)+\eta=0
\quad\Longrightarrow\quad
\pi_y=q_y e^{r_y/\beta}e^{\eta/\beta-1}.
$$

最后一个因子对所有回答相同。先算未归一化的权重 $q_y e^{r_y/\beta}$，把它们加起来，记作 $Z(x)$，再将每个权重除以 $Z(x)$，概率和就恰好等于 1。目标的各项分别只依赖对应的 $\pi_y$，二阶导均为 $-\beta/\pi_y<0$，因此这个使一阶导满足约束条件的分布给出最大值，记作 $\pi^*$。

$$
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)},
\qquad Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}.
$$

例如只有两条回答，参考各给 $1/2$，奖励分别为 $\log3,0$，取 $\beta=1$。未归一化的权重是 $3/2,1/2$，相加得 $Z(x)=2$。最优策略给它们的概率就是 $3/4,1/4$。一条回答相对参考变得更常见，反映了它获得的奖励更高。

### Derivation

Add $\eta(\sum_y\pi_y-1)$ to the objective. At positive coordinates the derivative is $r_y-\beta(\log(\pi_y/q_y)+1)+\eta$. Setting it to zero gives $\pi_y=q_y e^{r_y/\beta}e^{\eta/\beta-1}$. Normalization fixes the common factor to $1/Z$. To check global optimality including the boundary, substitute $r_y=\beta\log(\pi_y^*/q_y)+\beta\log Z$ back into the objective. It becomes $\beta\log Z-\beta\sum_y\pi_y\log(\pi_y/\pi_y^*)$. Since $z-1-\log z$ has its unique minimum zero at one, the last sum is at least $\sum_{\pi_y>0}(\pi_y-\pi_y^*)\ge0$ with equality only at $\pi^*$. This proves uniqueness.

## 25 | 9–12 | Method | Implicit reward and pairwise DPO loss | 隐式奖励与成对损失

With fixed reference and $\beta>0$, a positive policy defines the canonical implicit reward $\beta\log(\pi_\theta/\pi_{\rm ref})$. For same-prompt comparisons any additive prompt term cancels. Standard DPO minimizes the pairwise negative log likelihood.

### 中文解释

从 $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}/Z(x)$ 出发，两边乘 $Z(x)$、除以 $\pi_{\mathrm{ref}}(y\mid x)$，取自然对数再乘 $\beta$，就能把奖励单独写在一边。

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

对胜者和败者分别写一行再相减，同一 $x$ 的 $\beta\log Z(x)$ 抵消。把待学策略 $\pi_\theta$ 放入这个关系。记 $h_\theta$ 为胜者与败者的“相对参考的对数概率提升量”之差，$z_\theta=\beta h_\theta$ 就是隐式奖励分差。沿用 Bradley–Terry 模型，把分差送入 sigmoid 得到胜者被偏好的概率 $P_\theta$，再取负对数作单个偏好对的损失 $\ell_{\mathrm{DPO}}$。

$$
\begin{aligned}
h_\theta&=\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)},\\
z_\theta&=\beta h_\theta,\qquad P_\theta=\sigma(z_\theta),\qquad
\ell_{\mathrm{DPO}}=-\log P_\theta .
\end{aligned}
$$

每个回答都按自己的已记录前缀累加 token log 概率，含 EOS。这里的相对概率可以直接从 $\pi_\theta(y_w\mid x)/\pi_\theta(y_l\mid x)$ 读出。取对数后减去参考模型的同一项，就是 $h_\theta$。只有两条回答时，这个概率之比就是胜者的赔率（odds）$p/(1-p)$，其中 $p$ 是模型生成胜者的概率。若 $\pi_\theta=\pi_{\mathrm{ref}}$，即使参考模型更常生成 winner，预测偏好概率仍为 $1/2$。

- 若 $K$ 条回答构成无并列的完整排序，从中挑两个就得到一个方向已知的偏好对，共 $\binom K2=K(K-1)/2$ 对。比如 3 条能拆 3 对，4 条能拆 6 对。如果两道题各自的损失总和都是 3，那么每题内部的每对平均损失分别是 $3/3=1$、$3/6=1/2$。来自同一排序的比较共享回答，因此训练所用的平均成对损失与对整份排名单独建模具有不同的统计含义。
- 课件的标准 DPO 直接用固定偏好数据训练策略，保留参考模型。无需独立训练 RM、critic 或执行 PPO rollout。KL 关系已进入隐式奖励，标准损失里没有另加一项 KL。

完整排序下对所有 $i<j$ 求 $\ell_{ij}=-\log\sigma(\beta h_{ij})$，组内平均为 $\sum_{i<j}\ell_{ij}/\binom K2$。真实标签只比较整句，不能单靠它定位决定胜负的 token。

### Proof

For a fixed prompt write $q_y$ for the frozen reference. Solving $\pi^*_y=q_y e^{r_y/\beta}/Z$ for rewards gives $r_y=\beta\log(\pi^*_y/q_y)+\beta\log Z$. Conversely, setting $r_y=\beta\log(\pi_\theta(y)/q_y)$ makes $q_y e^{r_y/\beta}=\pi_\theta(y)$ and the normalizer one. Hence this canonical choice recovers the policy. Subtracting the loser’s reward from the winner’s cancels the common constant and gives $\beta h$, where $h=\log(\pi_\theta(y_w)/q_w)-\log(\pi_\theta(y_l)/q_l)$. Normalizing the two exponentiated rewards yields $\sigma(\beta h)$. Negating its logarithm and averaging over recorded pairs gives the training loss. A strict ranking contributes $(K-1)+\cdots+1=K(K-1)/2$ labeled pairs, which can be correlated.

## 25 | 13–14 | Algorithm | DPO gradient and update weight | 梯度方向与相对概率

For a hard preference label, the descent update scales the difference of the winner and loser log-policy gradients by $\alpha\beta(1-P_\theta)$. The objective favors higher relative odds.

### 中文解释

令 $z_\theta=\beta[\log(\pi_w/q_w)-\log(\pi_l/q_l)]$，$q$ 为冻结参考，$P_\theta=\sigma(z_\theta)$。用 $g_w$ 和 $g_l$ 记策略对胜者和败者各自的对数概率梯度，例如 $g_w=\nabla_\theta\log\pi_\theta(y_w\mid x)$。参考模型固定，所以 $\nabla_\theta z_\theta=\beta(g_w-g_l)$。外层损失是 $-\log P_\theta$，对分差 $z_\theta$ 求导时得到 $(-1/P_\theta)P_\theta(1-P_\theta)=P_\theta-1$。把这两个导数相乘，再用步长 $\alpha$ 做梯度下降，就有

$$
\begin{aligned}
\nabla_\theta\ell_{\mathrm{DPO}}&=\beta(P_\theta-1)(g_w-g_l),\\
\Delta\theta_{\text{descent}}&=\alpha\beta(1-P_\theta)(g_w-g_l).
\end{aligned}
$$

- 若 $P_\theta=0.1$，乘数是 $0.9\beta$。若已到 $0.9$，乘数只剩 $0.1\beta$。上式第二行已包含梯度下降的负号。
- 优化的是胜负回答相对于参考的概率比。若 winner 概率从 $0.4$ 降到 $0.35$，loser 从 $0.3$ 降到 $0.1$，比值仍从 $4/3$ 升到 $3.5$。因此 winner 绝对概率未必上升。

### 伪代码与代价

~~~text
Read one fixed prompt, winner and loser
For each response sum token log probabilities including EOS
Subtract its frozen reference log probability
h ← adjusted winner score − adjusted loser score
Descend on −log σ(β h). Repeat over recorded pairs
~~~

一对回答共 $L$ 个 token。给定各位置对数概率后，累加时间 $O(L)$，额外累计量 $O(1)$。另需策略前向、反向和参考打分，可预存参考和。

### Derivation

Let $h=\log\pi_\theta(y_w)-\log q_w-\log\pi_\theta(y_l)+\log q_l$ at a fixed prompt. For $P=\sigma(\beta h)$, differentiation gives $dP/dh=\beta P(1-P)$, so $d(-\log P)/dh=-\beta(1-P)$. Both $q$ terms are constant. Multiplying by $\nabla h$ and the negative step size yields $\alpha\beta(1-P)(\nabla\log\pi_w-\nabla\log\pi_l)$. This increases the margin to first order when the gradient is nonzero. A winner can lose absolute probability if the loser falls proportionally more.
