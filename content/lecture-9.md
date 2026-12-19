# CSC6129 · Week 9

## 22 | 4–10 | Definition | Autoregressive policy and teacher forcing | 生成、序列概率和监督微调

A language policy maps $s_t=(x,y_{<t})$ to a distribution over the vocabulary. The next state appends the sampled token. A finite response stops at EOS or the prescribed length limit. The response probability is $\prod_t\pi_\theta(y_t\mid x,y_{<t})$. Teacher forcing uses the recorded prefix at every step.

### 中文解释

模型收到一道问题或提示，叫 **prompt**，记为 $x$。它写出的完整回答记为 $y$，由词表中一个个可选的文字单位 **token** 组成。token 可以是一个词、词的一部分、标点或特殊标记。生成按 $t=1,2,\ldots,T$ 编号，$T$ 是这条回答实际生成的 token 数，$y_t$ 是第 $t$ 个，$y_{<t}$ 是此前已经写出的所有 token。这里 $y_t$ 表示文字，Week 8 的 PPO 用同一字母表示 critic 的数值目标。

比如提示是“法国的首都是？”。选第一个 token 时只有提示可看。若已经生成 Paris，选第二个时的状态就是“提示加 Paris”，本步可以选择句点。把刚生成的内容加到末尾称为**追加到前缀**。可将整套过程对应如下。

| MDP 中的量 | 单次回答生成 |
|---|---|
| 初始状态与当前状态 | 初始只有 prompt $x$，之后 $s_t=(x,y_{<t})$ |
| 动作与策略 | 动作是下一个 token $y_t$，策略是对词表 logits 做 softmax |
| 转移与终止 | 把抽到的 token 追加到前缀，遇到表示结束的特殊 token（end of sequence，EOS）或达到长度上限时停止 |
| 奖励与回报 | 课件取 $\gamma=1$。仅有终局分数时，用 $R(x,y)$ 表示对完整回答打的终局分数，每个位置的回报都是这个分数 |

**序列概率靠条件概率相乘。** 追加 token 是确定的，但抽哪个 token 是随机的。用链式法则，不需要假设 token 独立。

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),\qquad
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

例如 Paris、句点、EOS 三步条件概率依次为 $0.5,0.4,0.8$，整句概率为 $0.16$。EOS 是结束标记，也是一个动作。预训练预测文本中的下一个 token，监督微调（Supervised Fine-Tuning，SFT）用示范答案的真实前缀（teacher forcing）。在 teacher forcing 中，算第 $t$ 个位置时总是喂入示范的前缀。模型自己生成回答时，下一步看到的是自己刚才写的内容。这样一次生成一个 token、再用先前的输出作为输入的过程叫自回归生成（autoregressive generation）。记示范数据集为 $\mathcal D_{\mathrm{SFT}}$，里面每条记录包含一个提示 $x$ 和一条示范回答 $y^*$，示范长度为 $T^*$。如果模型给示范 token 的概率是 $p$，单步损失为 $-\log p$。例如让概率从 $1/2$ 提到 $1$，损失会从 $\log2$ 降到 0。把示范中各位置的损失相加，再在提示和示范对上求平均，就得到只计算回答部分的监督微调损失（response-only SFT）。提示只作为已知条件。

$$
L_{\mathrm{SFT}}(\theta)=
-\mathbb E_{(x,y^*)\sim\mathcal D_{\mathrm{SFT}}}
\left[\sum_{t=1}^{T^*}\log\pi_\theta(y_t^*\mid x,y^*_{<t})\right].
$$

分词器把文字映射为词表中的编号，可以表示单词、词的一部分、标点和特殊符号。对上下文算出分数 $z_\theta(v)$，概率为 $\exp z_\theta(v)/\sum_{u\in\mathcal V}\exp z_\theta(u)$。同一网络服务于所有前缀。第 8 页要求向初学者解释过拟合，偏好比较能区分两个内容相关、可读性不同的答案。

### Proof

A prefix followed by token $y_t$ has probability equal to that of the prefix times $\pi_\theta(y_t\mid x,y_{<t})$. Starting from the empty response of conditional probability one and multiplying successively gives the complete sequence probability, including EOS when emitted. Taking logarithms turns the product into a sum. Evaluating it on demonstration prefixes and negating yields the response-only supervised loss. Conditioning on the prompt excludes its own likelihood from this loss.

## 22 | 11–13 | Result | Terminal reward and delayed credit | 最后的奖励如何影响前面的词

With a fixed terminal score, no intermediate reward and $\gamma=1$, every generated token has the same return. Its score gradient and prefix baseline can still differ by position.

### 中文解释

**为什么最后的奖励能训练前面每个 token？** 对固定提示 $x$，令 $J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y)$ 表示按当前策略反复回答的平均得分，求和遍历可能的完整回答。训练许多提示时再对提示取平均。固定奖励函数 $R$，先对每条回答被生成的概率求导，再将整句的对数概率展开为逐 token 之和。

$$
\begin{aligned}
\nabla_\theta J_x
&=\sum_y R(x,y)\nabla_\theta\pi_\theta(y\mid x)\\
&=\mathbb E_{y\sim\pi_\theta}\left[
 R(x,y)\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(y_t\mid s_t)\right].
\end{aligned}
$$

前面的 token 改变了后面的生成条件。若即时奖励为 $(0,0,1)$，则回报为 $(1,1,1)$。减去前缀价值 $(0.4,0.6,0.8)$ 后，三步权重分别是 $(0.6,0.4,0.2)$。同一终局分数仍能产生不同的更新权重。

### Derivation

For each $t$, $G_t=\sum_{k=t}^T r_k=R(x,y)$. Differentiate the finite sum $\sum_y\pi_\theta(y\mid x)R(x,y)$ with the reward fixed. Replace $\nabla\pi$ by $\pi\nabla\log\pi$ and expand the response log probability into the sum of conditional token log probabilities. This gives $\mathbb E_y[R(x,y)\sum_t\nabla\log\pi_\theta(y_t\mid s_t)]$. For each fixed prefix, a fixed baseline times the expected score equals $V(s_t)\nabla\sum_a\pi_\theta(a\mid s_t)=0$. Subtracting this baseline preserves the mean.

## 23 | 15–17 | Method | RLHF stages and preference pairs | 三阶段流程与可记录的偏好

In PPO-based reinforcement learning from human feedback, demonstrations train the initial policy, labeled comparisons train a scalar reward model, and scores on fresh responses guide the policy update.

### 中文解释

**人只选出了更好的回答，怎样得到强化学习要用的奖励？** 从人类反馈进行强化学习（RLHF）的课堂流程有三步。先用示范答案做 SFT。再请人比较同一个提示 $x$ 下的两个回答，把胜者记作 $y_w$（winner），另一条记作 $y_l$（loser），这一条偏好数据就是 $(x,y_w,y_l)$。用许多这样的记录训练**奖励模型**（reward model，RM）。它用参数 $\phi$ 读取提示与完整回答，先将文字编码为一组数，再由输出层把它们变成一个实数分数 $r_\phi(x,y)$。最后固定 $\phi$，用它给策略新生成的回答打分，作为优化策略的奖励。

只记录人实际给出的比较。例如编辑从 A、B、C 三个摘要中挑了 B 为最佳，就得到 B 优于 A、B 优于 C 两条记录。A 与 C 谁更好仍待比较。若编辑给出完整顺序 B、A、C，才能额外得到 A 优于 C。这个判断对应样卷第 3 题。

用相同提示和评判标准比较候选，留出未训练的提示做评估。奖励模型从完整回答的隐藏表示经标量输出层给出任意实数。策略则对下一 token 输出概率分布。

### Proof

For three alternatives with a single best response $B$, both strict orders $B\succ A\succ C$ and $B\succ C\succ A$ yield exactly the same observation. Only $B\succ A$ and $B\succ C$ are identified. A reward model can train on these two labels without inventing a third. A scalar fit then permits scoring an unseen response even when no person has compared it in the current rollout.

## 23 | 18–22 | Result | Bradley–Terry likelihood and reward hacking | 偏好概率、损失和过度优化

For two responses to the same prompt, the Bradley–Terry model assigns win probability $\sigma(r_w-r_l)$. The mean negative log likelihood trains the reward model. Only differences are identifiable.

### 中文解释

**Bradley–Terry 偏好模型。** 写 $y_w\succ y_l$ 表示人更偏好前者。用 $P$ 表示模型预测这一比较结果的概率，$\sigma$ 是考点 16 用过的 sigmoid。令 $r_w=r_\phi(x,y_w),r_l=r_\phi(x,y_l)$，$d=r_w-r_l$。分数可以是任意实数，比较概率为

$$
P(y_w\succ y_l\mid x)=\frac{e^{r_w}}{e^{r_w}+e^{r_l}}
=\sigma(d),\qquad \sigma(d)=\frac1{1+e^{-d}}.
$$

若 $c(x)$ 表示只依赖提示的常数，给同一提示下的所有回答都加 $c(x)$，分差保持原值，偏好概率也保持原值。两分数相同则 $P=1/2$。如果记录说胜者获选，模型赋给这个已观察结果的概率 $P$ 称为它的**似然**（likelihood）。训练要让这样的概率变大，等价于把负对数似然 $-\log P$ 尽量变小，然后在偏好记录上求平均。将一对回答的奖励模型损失记作 $\ell_{\mathrm{RM}}$，求导时简写为 $\ell$，则

$$
\begin{aligned}
\ell_{\mathrm{RM}}&=-\log\sigma(d)=\log(1+e^{-d}),\\
\frac{d\ell}{dd}&=-\frac{\sigma(d)(1-\sigma(d))}{\sigma(d)}=P-1,\\
\frac{\partial\ell}{\partial r_w}&=P-1,\qquad
\frac{\partial\ell}{\partial r_l}=1-P.
\end{aligned}
$$

例如 $r_w=0.3,r_l=-0.2$ 时，$P\approx0.622$，损失约 $0.474$，两个导数约 $-0.378,+0.378$。若把两个分数视为独立参数，梯度下降会抬高胜者分、降低败者分。实际网络用同一组参数 $\phi$ 给两条回答打分。继续用链式法则，有 $\nabla_\phi\ell=(P-1)(\nabla_\phi r_w-\nabla_\phi r_l)$。这一步更新的是奖励模型，下一阶段才更新生成回答的策略。

**为什么需要约束？** 奖励模型是人类判断的近似。持续追高模型分数可能利用评分误差，出现预测分数上升、人类偏好反而下降的 reward overoptimization。应在留出的 prompts 上做独立评估。Week 9 第 33 页的 InstructGPT 结果说明该实验中后训练能改善人类偏好，图中 PPO-ptx 指在 PPO 更新时还混合了预测预训练文本下一 token 的训练目标。

第 20 页若把分数当独立参数，步长 $0.1$ 会把它们改成约 $0.338,-0.238$。第 22 页虚线继续升高而实际偏好下降，表明代理奖励可能被过度优化。

### Derivation

Normalize the positive strengths $e^{r_w},e^{r_l}$ and divide by $e^{r_w}$ to get $P=1/(1+e^{-(r_w-r_l)})$. Adding the same prompt-dependent offset cancels in the difference. With $d=r_w-r_l$, $\ell=-\log P=\log(1+e^{-d})$, hence $d\ell/dd=-e^{-d}/(1+e^{-d})=P-1$. The two partial derivatives are $P-1$ and $1-P$. For shared parameters the gradient is $(P-1)(\nabla r_w-\nabla r_l)$. Averaging over observed comparisons gives the empirical pairwise loss. No part of this calculation ensures that the score predicts preferences on every newly generated answer.

## 24 | 23–26 | Result | Sequence KL and token rewards | KL 的方向、拆分与奖励

At collection, the expected sequence log ratio under the rollout policy is its KL divergence from the frozen reference. A single token contribution may be negative even though the divergence is nonnegative. With one terminal score, the collected reward at step $t$ is $\tilde r_t=\mathbf1\{t=T\}R(x,y)-\beta\log[\pi_{\rm old}(y_t\mid s_t)/\pi_{\rm ref}(y_t\mid s_t)]$, assuming reference support on generated tokens.

### 中文解释

**这个代价怎样计算？** 对两个离散分布 $p,q$，用 $p_y,q_y$ 表示它们给结果 $y$ 的概率。假设 $p_y>0$ 的结果也有 $q_y>0$。Kullback–Leibler 散度（KL divergence）定义为 $D_{\mathrm{KL}}(p\Vert q)=\sum_{y:p_y>0}p_y\log(p_y/q_y)$。读法是“先按左边的 $p$ 抽取结果，再平均当前与参考的对数概率比”。它非负，两分布相同时为 0，一般交换两分布会改变数值。例如两条回答当前各有 $1/2$ 的概率，参考概率为 $(1/4,3/4)$，两个样本项分别是 $\log2$ 和 $\log(2/3)$，平均是 $\tfrac12\log(4/3)>0$。

对固定提示 $x$，这里的两个分布是当前策略和参考策略给**完整回答**的概率。以系数 $\beta>0$ 调节偏离的代价（与机器人例题里的转移概率分别定义），用平均奖励减去该代价，最大化

$$
J_x(\theta)=\mathbb E_{y\sim\pi_\theta}[r_\phi(x,y)]
-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}}),\qquad \beta>0.
$$

由序列概率的连乘公式，整句概率取对数后是各 token 对数概率的和，整句的对数比也可逐 token 相减。采集时 $\pi_\theta=\pi_{\mathrm{old}}$。记 $k_t$ 为已生成 token 的旧策略与参考策略的对数概率比，$\tilde r_t$ 为生成该 token 后记下的奖励。每个位置都扣 $\beta k_t$，最后一个位置还收到整句分数，指示函数 $\mathbf1\{t=T\}$ 正好只在该位置取 1。

$$
k_t=\log\frac{\pi_{\mathrm{old}}(y_t\mid s_t)}{\pi_{\mathrm{ref}}(y_t\mid s_t)},\qquad
\tilde r_t=-\beta k_t+\mathbf1\{t=T\}r_\phi(x,y).
$$

单个 $k_t$ 可以为负。非负性适用于按正确分布取期望后的 KL。$\beta$ 越大，偏离参考分布的代价越高。此处已把 KL 算进奖励，按这个做法求 PPO 目标时不要重复扣一次。

### Proof

Write $p$ for the sampling distribution and $q$ for the reference with $q>0$ on the support of $p$. For $z>0$, $z-1-\log z$ decreases up to one and increases thereafter, with minimum zero. Thus $p_y\log(p_y/q_y)\ge p_y-q_y$ on the support. Summing gives at least $1-\sum_{p_y>0}q_y\ge0$, with equality only for matching distributions. Factor both response probabilities along the same prefix sequence. The log of their ratio is the sum of token log ratios. Adding the terminal score once and subtracting $\beta$ times this sum gives total regularized reward. Its expectation is $\mathbb E_p[r_\phi]-\beta D_{\rm KL}(p\Vert q)$.

## 24 | 27–29 | Definition | Policy, reference, reward model and critic | 四个角色和旧策略快照

The reward model evaluates a completed response. The critic predicts expected remaining regularized return before a token. The reference is fixed across RL training. The old policy is fixed within one batch.

### 中文解释

**为什么要限制策略离原模型多远？** 只按奖励模型得分更新策略，某些能讨好评分器的答法可能越来越常见。保留一个固定的参考策略，让偏离参考分布付出代价。这样的额外约束项叫正则项（regularization）。训练时先辨认以下几份概率和分数。

| 对象 | 输入和输出 | 训练时怎样变化 |
|---|---|---|
| $\pi_\theta$，actor | 前缀 → 当前 token 分布 | 更新 |
| $V_w$，critic | 前缀 → 剩余正则化回报的期望 | 更新 |
| $r_\phi$，reward model | prompt 和完整回答 → 标量分数 | RL 阶段冻结 |
| $\pi_{\mathrm{ref}}$，reference | 前缀 → 参考概率，通常来自初始 SFT | 本课程的 RL 阶段一直冻结 |
| $\pi_{\mathrm{old}}$，采样快照 | 给出这批数据采样时的概率 | 每批刷新一次，批内固定 |

前四行是课件的四种功能，最后一行是策略在采集该批数据时的快照。**分辨两个分母**可以看动机。问偏离初始 SFT 多远，就与 ref 比。问相对本批采样时改了多少，就与 old 比。

令 $V_t=V_{\rm old}(s_t)$。课件在有限回答上取 $\gamma=1$，令 $V_{T+1}=0$，以 $\delta_t=\tilde r_t+V_{t+1}-V_t$ 计算 $\hat A_t=\sum_{l=0}^{T-t}\lambda^l\delta_{t+l}$，价值目标 $\hat G_t=V_t+\hat A_t$。

### Proof

At collection the sampler has probability $\pi_{\rm old}$, so the stored cost uses $\log(\pi_{\rm old}/\pi_{\rm ref})$. In optimization the aim is to compare a new probability with that sampling probability, giving $\pi_\theta/\pi_{\rm old}$. A fixed reference generally cannot replace the denominator after the sampler changes. For $\lambda=1$, summing $\tilde r_j+V_{j+1}-V_j$ from $t$ to $T$ cancels the interior values. Adding $V_t$ leaves $\sum_{j=t}^T\tilde r_j$, since the final continuation is zero. Thus the critic predicts the remaining regularized sum.

## 24 | 25,30–33 | Algorithm | Token-level PPO for RLHF | 从整句打分到逐词更新

Use the recorded prefix and token in both probabilities. Maximize the batch mean of the sums of clipped token terms. Mask prompts and padding and count EOS when generated.

### 中文解释

课件第 25、32 页取 $r_\phi=1,\beta=0.1,\gamma=\lambda=1$。先算每步修正后的奖励，再从右往左累加剩余回报，最后减去 $V_{\mathrm{old}}$。

| token | $k_t$ | $\tilde r_t$ | 剩余回报 $\hat G_t$ | $V_{\mathrm{old}}$ | $\hat A_t$ |
|---|---:|---:|---:|---:|---:|
| Paris | 0.2 | −0.02 | 0.95 | 0.40 | 0.55 |
| 句点 | −0.1 | 0.01 | 0.97 | 0.60 | 0.37 |
| EOS | 0.4 | 0.96 | 0.96 | 0.80 | 0.16 |

核对首项，$-0.02+0.01+0.96=0.95$。优化时 Paris 的概率由 $0.5$ 升到 $0.7$，$\rho=0.7/0.5=1.4$。若 $\epsilon=0.2$，则 $\ell=\min(1.4\times0.55,1.2\times0.55)=0.66$。critic 此处拟合的是 $0.95$，而 $0.55$ 是 actor 用的优势。

优化一批时保留旧回答和前缀，当前模型重算所记录 token 的概率。只统计生成的回答位置，含 EOS。提示是题目给的，padding 是为了把不同长度的记录补齐而填入的占位符，这两类位置都从求和中排除。更新数轮后才刷新快照并重新采样。

**注意平均的顺序。** 令 $i$ 标记第几条回答，$T_i$ 是它的 token 数，$\ell_{i,t}$ 是这条回答在第 $t$ 个 token 上的裁剪目标贡献。若一批有 $B$ 条回答，Week 9 第 30 页把一条回答的各项相加后再做批平均。Week 11 第 17 页的 GRPO 先除以每条回答自己的长度。下面的 $G$ 是同一个提示下采到的回答条数。只比较奖励部分时，两种写法是

$$
\underbrace{\frac1B\sum_{i=1}^B\sum_{t=1}^{T_i}\ell_{i,t}}_{\text{Week 9 PPO}}
\qquad\text{和}\qquad
\underbrace{\frac1G\sum_{i=1}^G\frac1{T_i}\sum_{t=1}^{T_i}\ell_{i,t}}_{\text{Week 11 GRPO}}.
$$

同一批内若回答长度不同，多一个 $1/T_i$ 就会改变各回答的相对权重。

每个位置的贡献为 $\min\{\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\}$。第 33 页以 175B SFT 为对照，比的是独立人评胜率。模型大小不能单独决定人类偏好。

### 伪代码与代价

~~~text
Freeze reward model and reference
Snapshot current policy and critic. Generate responses
Store old probabilities and regularized rewards
Compute advantages and fixed critic targets
For each pass recompute current scores and values
Optimize clipped actor objective and value regression
Refresh rollouts
~~~

设本批有效回答 token 数为 $L$，优化轮数为 $K$。除网络前向、反向及生成外，奖励与优势扫描 $O(L)$，各轮标量处理合计 $O(KL)$，记录 $O(L)$。

### Proof

The three stored rewards are $-0.1(0.2)=-0.02$, $-0.1(-0.1)=0.01$ and $1-0.1(0.4)=0.96$. With unit discount and unit trace parameter the targets are the suffix sums $0.95,0.97,0.96$. Subtracting the three old values yields $0.55,0.37,0.16$. The first ratio is $0.7/0.5=1.4$. The smaller of $1.4(0.55)$ and $1.2(0.55)$ is $0.66$. The reference penalty already entered these targets. Subtracting it a second time would change the objective.
