# CSC6129 · Week 11

## 28 | 4–7 | Method | Reinforcement learning with verifiable rewards | 可验证结果与策略梯度

RLVR specifies the feedback source. For a fixed terminal verifier and unit discount, one on-policy sample gives the gradient estimator $R(x,y)\sum_t\nabla\log\pi_\theta(y_t\mid h_t)$. The checker need not be differentiable.

### 中文解释

**如果回答能自动判对错，怎样给策略反馈？** 可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards，RLVR）用可重复执行的规则或检查器（verifier）给结果打分。组相对策略优化（Group Relative Policy Optimization，GRPO）则可以把同一道题的多次得分放在一起，用来判断某一条回答的相对表现。数学题可以抽取最终答案检查等价性，程序题可以奖励“全部测试通过”或“通过测试的比例”。验证器可以使用标准答案，策略无需看到它。由考点 22 的推导，梯度作用在 $\log\pi_\theta$ 上，因此 checker 本身无须可微。最终结果通过检查也不能保证每个中间步骤都正确。

若 $K$ 个测试中通过 $j$ 个，全通过奖励是 $\mathbf1\{j=K\}$，比例奖励为 $j/K$。例如通过 3/4 的测试，前者给 0，后者给 $0.75$。检查器漏掉错误，会给错误结果正反馈。

### Proof

Fix $x$. Since the checker does not depend on $\theta$, differentiating $J_x=\sum_y\pi_\theta(y\mid x)R(x,y)$ only differentiates the probability. Replace $\nabla\pi_\theta$ by $\pi_\theta\nabla\log\pi_\theta$. Factor each sequence probability into conditional token probabilities and take the log. The resulting sum is the stated expectation. Only model probabilities require derivatives, even if $R$ is an indicator.

## 28 | 8–10 | Result | Full-group and leave-one-out baselines | 全组均值与留一法

For $G>1$ conditionally independent on-policy responses to one prompt, before standardization, clipping or length weighting, the full-group centered estimator has expectation $(G-1)/G$ times the reward gradient. The leave-one-out version preserves it.

### 中文解释

同题独立采样 $G>1$ 次，奖励为 $R_i$，$\bar R=\sum_iR_i/G$。**怎样判断这条回答比平常好多少？** 固定同一提示和同一个采样策略，独立生成 $G>1$ 条回答。这里的 $G$ 是**回答条数**，前面带时间下标的 $G_t$ 是回报。用 $i,j$ 给组内回答编号，$R_i$ 是第 $i$ 条的结果奖励。组平均是 $\bar R=(1/G)\sum_{j=1}^G R_j$。从每条奖励减去组平均，叫中心化，所得差值记作 $C_i=R_i-\bar R$。例如三条奖励为 $(1,0,0)$，均值为 $1/3$，差值为 $(2/3,-1/3,-1/3)$。这些差值总是满足 $\sum_i C_i=0$。组内比较可以替代单独拟合一个价值网络。

为了检查“减基线不改变平均梯度”的证明还能否使用，先留出第 $i$ 条，只对其余 $G-1$ 条求平均。这个参照叫**留一法基线**（leave-one-out baseline），记作 $b_{-i}=\frac1{G-1}\sum_{j\ne i}R_j$。在上面的例子里，第一条的基线是 0，第二条的基线是 $1/2$。把第 $i$ 个奖励从组均值拆出来，

$$
\bar R=\frac{R_i+(G-1)b_{-i}}G,\qquad
R_i-\bar R=\frac{G-1}{G}(R_i-b_{-i}).
$$

给定 prompt，独立同策略采样时，$b_{-i}$ 与第 $i$ 条回答独立。记 $g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$。给定提示，$g_i$ 的期望为零。因此 $\mathbb E[b_{-i}g_i]=\mathbb E[b_{-i}]\mathbb E[g_i]=0$，减去留一基线就保留了原来的平均梯度。再乘上前一行的系数，可得

$$
\mathbb E[(R_i-b_{-i})g_i]=\nabla J_x,\qquad
\mathbb E[(R_i-\bar R)g_i]=\frac{G-1}{G}\nabla J_x.
$$

全组均值包含自己的奖励，所以不能原封不动套用独立基线的结论。**这个比例只针对标准化、裁剪、长度加权之前的 on-policy 奖励梯度。** 固定 $G$ 时只改变这部分的尺度，也会改变它相对 KL 项的强弱。

### Derivation

Let $g_i=\nabla\log\pi_\theta(y_i\mid x)$ and $b_{-i}=\sum_{j\ne i}R_j/(G-1)$. Given the prompt, $b_{-i}$ and $g_i$ are independent, and $\mathbb E[g_i]=\sum_y\nabla\pi_\theta(y\mid x)=0$. Hence $\mathbb E[(R_i-b_{-i})g_i]=\sum_y R(x,y)\nabla\pi_\theta(y\mid x)=\nabla J_x$. Subtracting $\bar R=(R_i+(G-1)b_{-i})/G$ from $R_i$ gives $(G-1)(R_i-b_{-i})/G$ exactly. Multiplication by the score and averaging proves the claim. Random normalization can alter this expectation.

## 28 | 11–13 | Example | Group-relative advantages and zero variance | 总体标准差与无差异组

Use the population standard deviation and a positive stabilizer. Every response token shares its response’s advantage. An equal-reward group has zero task advantage even when all answers are correct. With $\bar R=G^{-1}\sum_iR_i$ and $s_R^2=G^{-1}\sum_i(R_i-\bar R)^2$, use $\hat A_i=(R_i-\bar R)/(s_R+\delta)$ for $\delta>0$.

### 中文解释

还可以把“多得几分”改成“高出组平均几个标准差”。把组内每个差值平方、取平均，再开平方根，得到与奖励同单位的**标准差** $s_R$。除以这个尺度得到第 $i$ 条回答的标准化优势 $\hat A_i$，并让其第 $t$ 个 token 也用同一优势 $\hat A_{i,t}$。在分母加很小的正常数 $\delta$ 防止所有人同分时除以零，此处的 $\delta$ 与考点 11 的 TD 误差含义不同。

$$
s_R=\sqrt{\frac1G\sum_{j=1}^G(R_j-\bar R)^2},\qquad
\hat A_i=\frac{R_i-\bar R}{s_R+\delta},\qquad
\hat A_{i,t}=\hat A_i .
$$

这里把本组全体回答作为计算对象，平方偏差之和除以 $G$。例如 $(1,1,0,0)$ 的四个偏差都是正负 $1/2$，所以 $s_R=\sqrt{(1/4+1/4+1/4+1/4)/4}=1/2$。在 $s_R>0$ 时忽略很小的稳定项，可得到下表。

| 奖励 | $\bar R$ | $s_R$ | 组内优势 |
|---|---:|---:|---|
| $(1,1,0,0)$ | $1/2$ | $1/2$ | $(1,1,-1,-1)$ |
| $(1,0,0,0)$ | $1/4$ | $\sqrt3/4$ | $(\sqrt3,-1/\sqrt3,-1/\sqrt3,-1/\sqrt3)$ |
| 全对或全错 | 1 或 0 | 0 | 此时必须保留稳定项，得到全 0 |

最后一种情况没有组内奖励差异，任务奖励项不给梯度，但 KL 或其他组仍可推动参数变化。若每次独立答对的概率为 $p$，则

$$
\Pr(\text{both outcomes})=1-p^G-(1-p)^G.
$$

右边扣除了全对和全错两种互斥情况。$p=1/2,G=4$ 时为 $7/8$。过难、过易的问题更常缺乏组内对比。

### Proof

If $m$ of $G$ binary rewards are one, set $f=m/G$. The mean is $f$ and the variance is $f(1-f)^2+(1-f)f^2=f(1-f)$. The respective advantages are $(1-f)/(\sqrt{f(1-f)}+\delta)$ and $-f/(\sqrt{f(1-f)}+\delta)$. For $f=0$ or $1$, each observed numerator is zero. For independent success probability $p$, the events of all successes and all failures are disjoint and have probabilities $p^G$ and $(1-p)^G$. Their complement has probability $1-p^G-(1-p)^G$.

## 29 | 15–17,20–22 | Algorithm | GRPO surrogate and normalization | 双层平均与训练流程

In outcome-supervised GRPO, average token contributions within each response and then average responses. Use the group advantage without a learned critic. Subtract the reference penalty outside group standardization.

### 中文解释

**计算顺序。** 用 $\pi_{\mathrm{old}}$ 对每个问题采一组回答，评分并固定 $\hat A_i$。然后在同一批前缀和 token 上，重算当前概率、裁剪项和参考惩罚。训练若干轮后，更新采样快照并重新生成。

现在固定第 $i$ 条回答的第 $t$ 个 token，记作 $y_{i,t}$，它出现前的提示及前文是 $h_{i,t}=(x,y_{i,<t})$。分子分母都要用**同一前缀下这个已记录 token 的概率**。下式简写 $\pi_\theta$ 等概率时，都省去了 $(y_{i,t}\mid h_{i,t})$。用 $\rho_{i,t}$ 衡量当前相对采样时的概率变化，用 $z_{i,t}$ 表示参考概率除以当前概率，由它算出偏离参考的单步代价 $k_{i,t}$。

$$
\rho_{i,t}=\frac{\pi_\theta}{\pi_{\mathrm{old}}},\qquad
z_{i,t}=\frac{\pi_{\mathrm{ref}}}{\pi_\theta},\qquad
k_{i,t}=z_{i,t}-\log z_{i,t}-1.
$$

$\mathcal D$ 表示题目的抽样分布，$y_{1:G}$ 表示同一题的全部 $G$ 条回答，第 $i$ 条长 $T_i$ 个 token。每个位置将 $\rho_{i,t}$ 和整条回答的优势 $\hat A_i$ 代入考点 21 的裁剪函数 $\ell$，扣除 $\beta k_{i,t}$。先在这一条回答内求平均，再将组内各回答等权平均，最后对抽到的题目和回答组取期望。这就是要最大化的 GRPO 目标。

$$
J_{\mathrm{GRPO}}=
\mathbb E_{x\sim\mathcal D,\,y_{1:G}\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[\frac1G\sum_{i=1}^G\frac1{T_i}\sum_{t=1}^{T_i}
\big(\ell(\rho_{i,t},\hat A_i)-\beta k_{i,t}\big)\right].
$$

- **两层平均。** $T_i$ 含 EOS。先在每条回答内部平均，再对回答平均。若两条回答长度为 2 和 8，每个 token 在组平均中的系数分别为 $1/4$ 和 $1/16$。直接把 10 个 token 一起平均会变成各 $1/10$，长回答的总权重随之增大。
- **两种归一化。** $s_R$ 控制不同问题的奖励尺度，固定中心化差值时组内波动越小，标准化值越大。$T_i$ 控制每条回答中单个 token 的权重。当 $\rho=1$ 时，未计组平均的单个 token 奖励梯度系数为 $\hat A_i/T_i$。
- **固定与重算。** 回答、前缀、奖励、优势、旧概率与参考参数都固定。当前策略概率、$\rho$ 和 $k$ 会变化。KL 直接放在组标准化之外，目标中没有 critic 回归项。使用可验证奖励时也不需要另训 RM，使用学习来的奖励同样可以做 GRPO。

具体代入 $\ell(\rho,A)=\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)$ 和 $\hat A_i=(R_i-\bar R)/(s_R+\delta)$。$\beta\ge0$。REINFORCE 可用提示基线，PPO 用前缀价值，GRPO 用同题的多条回答换掉价值模型的训练成本。

### 伪代码与代价

~~~text
Sample G responses to the same prompt from the snapshot
Score them. Compute mean, population spread and advantages
For each pass and each recorded token
  Recompute current / old and reference / current
  Compute the clipped reward term minus β times the KL term
Average by length, then by group. Ascend and refresh
~~~

$L=\sum_i T_i$。组统计 $O(G)$，$K$ 轮标量计算 $O(KL)$，记录 $O(G+L)$。另计多次生成、验证和网络计算。

### Proof

For $\rho=\pi_\theta/\pi_{\rm old}$, a positive fixed advantage yields $A\min(\rho,1+\epsilon)$, whereas a negative one gives $A\max(\rho,1-\epsilon)$ because multiplication reverses order. At $\rho=1$ both active branches have derivative $A$ with respect to the ratio, and $\nabla\rho=\rho\nabla\log\pi_\theta$. Thus the reward coefficient of each token is $\hat A_i/(GT_i)$. Summing the averaging weights over a response gives $1/G$ regardless of length. The penalty is added separately, so even a group with zero reward advantages can contribute a penalty gradient.

## 29 | 18–19 | Result | GRPO KL estimator | 为什么这个样本项非负

At a fixed prefix let $p$ be the current positive distribution and $q$ the positive reference. For $z=q_a/p_a$, $k=z-\log z-1\ge0$ and $\mathbb E_{a\sim p}k=D_{\rm KL}(p\Vert q)$.

### 中文解释

对 $z>0$，$\log z\le z-1$，故 $k\ge0$，等号仅在 $z=1$ 时成立。固定前缀，设 $p_a=\pi_\theta(a\mid h)$、$q_a=\pi_{\mathrm{ref}}(a\mid h)$，各概率为正。若 $a$ 从当前策略 $p$ 抽样，

$$
\begin{aligned}
\mathbb E_p[k]
&=\sum_a p_a\left(\frac{q_a}{p_a}-1-\log\frac{q_a}{p_a}\right)\\
&=\sum_a q_a-\sum_a p_a+\sum_a p_a\log\frac{p_a}{q_a}
=D_{\mathrm{KL}}(p\Vert q).
\end{aligned}
$$

同一批数据经过多次优化后，已记录的 token 仍来自 $\pi_{\mathrm{old}}$，不能直接套用“当前策略采样”的等式，此时课件将它用作代理惩罚。对照 Week 9 的 $\log(\pi_{\mathrm{old}}/\pi_{\mathrm{ref}})$，后者单个样本可以为负。

**课件例题。** $\hat A=1,\rho=1.4,\epsilon=0.2,z=0.8,\beta=0.04$。裁剪奖励项为 $1.2$，$k=0.8-\log 0.8-1\approx0.0231$，两项合起来是 $1.2-0.04(0.0231)\approx1.1991$。即使裁剪奖励项的梯度为 0，KL 项仍可能提供梯度。

第 19 页 $\epsilon=0.2$，取 $(\hat A,\rho)$ 为 $(1,1.4),(1,0.6),(-1,0.6),(-1,1.4)$，裁剪后的四项依次为 $1.2,0.6,-0.8,-1.4$。第一和第三项进入平台。

### Derivation

The derivative of $f(z)=z-\log z-1$ is $1-1/z$, negative below one and positive above. The minimum is $f(1)=0$. Taking expectation under $p$ gives
$$\sum_a p_a f(q_a/p_a)=\sum_a q_a-\sum_a p_a+\sum_a p_a\log(p_a/q_a).$$
Both distributions sum to one, proving the identity. With old-policy samples the first term would be $\sum_a p_{{\rm old},a}q_a/p_a$, generally different from one. The fixed-batch use is then a surrogate penalty.
