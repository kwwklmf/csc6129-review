# Assignment 1 · Fall 2026

## A1.1 | Policy Iteration with Inexact Policy Evaluation | 8,9 | 近似评估与策略迭代

Consider a continuing MDP with states $A,B$ and discount $\gamma=3/4$. Every transition and reward in the following table is deterministic.

| State | Action | Next state | Reward $R_{t+1}$ |
|---|---|---|---|
| $A$ | stay | $A$ | $1$ |
| $A$ | invest | $B$ | $0$ |
| $B$ | operate | $B$ | $2$ |
| $B$ | reset | $A$ | $0$ |

Start policy iteration from $\pi_0(A)=\text{stay}$ and $\pi_0(B)=\text{reset}$. At each improvement, keep the current action if it is tied for the maximum. All policy improvements are simultaneous across states.

### (a) (1 pt)
Write the Bellman expectation equations for $v_{\pi_0}$, and solve these equations. Compute all four action values $q_{\pi_0}(s,a)$, and obtain the first improved policy $\pi_1$.

### (b) (1.5 pts)
Evaluate $\pi_1$ exactly, and continue policy iteration until the policy no longer changes. Give the optimal policy and its exact state values.

### (c) (1.5 pts)
Suppose that, when improving $\pi_1$, we use an approximate value function $V$ instead of the exact value function $v_{\pi_1}$, with
$$\|V-v_{\pi_1}\|_\infty\le\varepsilon,\qquad \|u\|_\infty:=\max_{s\in\{A,B\}}|u(s)|.$$
The improvement now uses $r(s,a)+\gamma V(s')$, where $s'$ is the next state in the table. Find the exact range of $\varepsilon\ge 0$ for which **every** admissible $V$ makes the optimal action the **unique** greedy action in both states.

*Hint.* Write $V(A)=v_{\pi_1}(A)+e_A$ and $V(B)=v_{\pi_1}(B)+e_B$, and compare the two action scores at each state.

### (d) (1 pt)
To obtain the approximation in part (c), keep $\pi_1$ fixed and run synchronous iterative policy evaluation from $V_0(A)=V_0(B)=0$. Let $V_k$ denote the values after $k$ complete sweeps. Derive closed-form expressions for $V_k(A)$ and $V_k(B)$. Using the admissible range of $\varepsilon$ obtained in part (c), find the smallest integer $k\ge 0$ for which the error $\|V_k-v_{\pi_1}\|_\infty$ lies in that range.

## A1.2 | Off-Policy Learning: Monte Carlo Estimation and TD Updates | 10,11,12 | 重要性采样与三种 TD 更新

Consider an episodic chain with nonterminal states $s_0,\ldots,s_{H-1}$ and terminal state $\bot$, where $H\ge 1$ is an integer and $\gamma=1$. Every episode starts at $s_0$. At each nonterminal state there are two actions:

- *Continue:* at $s_j$ for $j<H-1$, move to $s_{j+1}$ with reward $0$; at $s_{H-1}$, terminate with reward $Z\sim\operatorname{Bernoulli}(\theta)$, where $0<\theta<1$.
- *Quit:* terminate immediately with reward $0$.

The target policy $\pi$ always continues. The behavior policy $b$ continues with probability $p\in(0,1)$ at each state and otherwise quits. Action randomization is independent across decisions. Each terminal reward draw $Z$ is independent of the actions and of all other episodes.

Collect $n\ge1$ independent episodes under $b$. Let $T_i$ be the number of actions in episode $i$, $G_i$ its return from $s_0$, and
$$\rho_i=\prod_{t=0}^{T_i-1}\frac{\pi(A_t^{(i)}\mid S_t^{(i)})}{b(A_t^{(i)}\mid S_t^{(i)})}.$$
Define the ordinary importance-sampling estimate and the uncorrected (naive) average of behavior-policy returns, respectively:
$$\widehat V_{\mathrm O}=\frac1n\sum_{i=1}^n\rho_iG_i,\qquad\widehat V_{\mathrm N}=\frac1n\sum_{i=1}^nG_i.$$
A *completed chain* chooses Continue at all $H$ states, regardless of its final reward. Write $q=p^H$. Define the bias as $\operatorname{Bias}_b(\widehat V):=\mathbb E_b[\widehat V]-v_\pi(s_0)$, where $\mathbb E_b$ averages over randomness in the $n$ episodes under $b$; zero bias means unbiasedness. The mean squared error is
$$\operatorname{MSE}_b(\widehat V)=\mathbb E_b[(\widehat V-v_\pi(s_0))^2]=\operatorname{Var}_b(\widehat V)+(\operatorname{Bias}_b(\widehat V))^2.$$

### (a) (1 pt)
Derive $v_\pi(s_0)$, the probability of a completed chain under the behavior policy $b$, and the importance-sampling weight for each of the following episode types: a completed chain and an episode that quits.

### (b) (1 pt)
Derive the expectation and mean squared error of $\widehat V_{\mathrm O}$ for estimating $v_\pi(s_0)$, in terms of $n,q,\theta$.

### (c) (1.5 pts)
Derive the bias and mean squared error of $\widehat V_{\mathrm N}$ for estimating $v_\pi(s_0)$, in terms of $n,q,\theta$. State which policy’s value the expectation of the naive estimator $\widehat V_{\mathrm N}$ equals.

For $H=2$, $p=1/2$, and $\theta=1/2$, use your results and those from part (b) to calculate both estimators’ MSEs when $n=1$, and find the smallest integer $n\ge1$ for which
$$\operatorname{MSE}_b(\widehat V_{\mathrm O})<\operatorname{MSE}_b(\widehat V_{\mathrm N}).$$

**Ungraded reflection (0 points).** Explain why the naive estimator can have smaller MSE for small $n$, and which error term remains as $n$ grows.

### (d) (1.5 pts)
For this part, set $H=2$, $p=1/2$, and step size $\alpha=1/2$. Suppose the current action-value estimates are
$$Q(s_0,\text{Continue})=\tfrac14,\quad Q(s_1,\text{Continue})=\tfrac12,\quad Q(s_1,\text{Quit})=0.$$
Observe the transition $s_0\xrightarrow{\text{Continue},R=0}s_1$, and suppose the next action selected by the behavior policy is Quit. For Sarsa and Expected Sarsa, use $b$ as the policy being evaluated. Compute the target and the updated $Q(s_0,\text{Continue})$ for Sarsa, Expected Sarsa, and Q-learning. Compute each update separately from the same initial estimates. Briefly explain how the three methods use the next action differently.

## A1.3 | Shared Features and Prediction Objectives | 13,14 | 共享特征下的三个解

Consider the deterministic episodic process
$$A\xrightarrow{R=0}B\xrightarrow{R=1}\bot,\qquad \gamma=1.$$
There is one action at each nonterminal state, so the policy $\pi$ is fixed. Approximate its value by a single scalar parameter:
$$\hat v(s,w)=w\,x(s),\qquad x(A)=1,\quad x(B)=2,\quad x(\bot)=0.$$
Use $\mu(A)=\mu(B)=1/2$.¹ In every expectation below, hold $w$ fixed and draw $S\sim\mu$. Let $S'$ and $R$ be its deterministic successor and reward, and let $G$ be the complete discounted return starting from $S$. Thus only the sampled state is random in these expectations.

For a fixed step size $\alpha>0$, write $w^+=w+\alpha h(w,S)$. Define the *expected update direction* and the expected updated parameter by
$$\bar h(w):=\mathbb E_{S\sim\mu}[h(w,S)],\qquad \mathbb E[w^+\mid w]=w+\alpha\bar h(w).$$
A *mean-update fixed point* is a weight $w^\dagger$ with zero expected parameter change: $\mathbb E[w^+\mid w=w^\dagger]=w^\dagger$, equivalently $\bar h(w^\dagger)=0$. Individual sampled updates need not be zero. No convergence proof is required.

¹ These probabilities are specified for illustration; the sample-based updates considered here do not require knowing them explicitly in practice.

### (a) (1 pt)
Compute the true values $v_\pi(A)$ and $v_\pi(B)$.

For comparison, consider a separate two-dimensional linear approximation $\hat v_{\mathrm{tab}}(s,\boldsymbol\theta)=\boldsymbol\theta^\top\boldsymbol\phi(s)$. Give one-hot feature vectors $\boldsymbol\phi(A)$ and $\boldsymbol\phi(B)$ that allow both true values to be represented exactly. There are multiple valid one-hot representations; you only need to give one. For the remainder of this part and parts (b)–(d), use the original scalar approximation $\hat v(s,w)=w\,x(s)$.

Show why the specified scalar feature map $\hat v(s,w)=w\,x(s)$ cannot represent both values exactly, and express the following objective explicitly in terms of $w$:
$$\mathrm{VE}(w)=\tfrac12(v_\pi(A)-\hat v(A,w))^2+\tfrac12(v_\pi(B)-\hat v(B,w))^2.$$

### (b) (1 pt)
Find the minimizer $w_{\rm MC}$ of $\mathrm{VE}(w)$ and its minimum error. For the sampled gradient Monte Carlo update
$$w^+=w+\alpha[G-\hat v(S,w)]x(S),$$
derive the expected update direction $\bar h_{\rm MC}(w)$ explicitly as a function of $w$, using the definition above. Solve $\bar h_{\rm MC}(w)=0$ to find the mean-update fixed point. Compare it with $w_{\rm MC}$.

### (c) (1.5 pts)
For semi-gradient TD(0), let
$$\delta(w,S)=R+\hat v(S',w)-\hat v(S,w),\qquad w^+=w+\alpha\delta(w,S)x(S).$$
Derive $\bar h_{\rm TD}(w)$ and solve $\bar h_{\rm TD}(w)=0$ for the mean-update fixed point $w_{\rm TD}$. Calculate $\mathrm{VE}(w_{\rm TD})$ and compare it with $\mathrm{VE}(w_{\rm MC})$ in part (b). Compute $\mathrm{VE}'(w_{\rm TD})$ and use it to determine whether $w_{\rm TD}$ minimizes $\mathrm{VE}(w)$.

### (d) (1.5 pts)
First derive the sampled negative gradient
$$-\frac{\partial}{\partial w}\left[\tfrac12\delta(w,S)^2\right],$$
including the target’s dependence on $w$. Then write
$$J(w)=\tfrac12\mathbb E_{S\sim\mu}[\delta(w,S)^2]$$
explicitly and derive $-J'(w)$ by averaging the sampled negative gradient over $S\sim\mu$. Find the minimizer $w_J$ of $J(w)$. Compare $w_J,w_{\rm MC}$, and $w_{\rm TD}$. Explain which derivative semi-gradient TD omits and why minimizing $J$ need not minimize VE.

# Assignment 2 · Fall 2026

## A2.1 | Policy Gradients, Baselines, and Actor–Critic | 16,17,19 | 策略梯度、基线与评论家

Consider an episodic MDP with start state $s$ and discount $\gamma=1$. At $s$, there are two available actions, $R$ and $L$. The transitions are deterministic:
$$s\xrightarrow{L,R_1=0}u\xrightarrow{R_2=1}\bot,\qquad s\xrightarrow{R,R_1=0}v\xrightarrow{R_2=3}\bot.$$
There is only one action at $u$ and $v$. At $s$, use $\pi_\theta(R\mid s)=p=e^\theta/(1+e^\theta)$ and $\pi_\theta(L\mid s)=1-p$. Let $G$ be the complete return from $s$ and $J(\theta)=\mathbb E_{\pi_\theta}[G]$. All expectations and variances below are over $A\sim\pi_\theta(\cdot\mid s)$, at fixed $\theta$ and fixed baseline/critic values.

### (a) (1 pt)
Derive $\partial_\theta\log\pi_\theta(R\mid s)$ and $\partial_\theta\log\pi_\theta(L\mid s)$. Find $J(\theta)$ and $J'(\theta)$. Express all four answers in terms of $p$.

### (b) (1.5 pts)
For an action-independent baseline $b$, define $g_b=(G-b)\partial_\theta\log\pi_\theta(A\mid s)$. For general $p\in(0,1)$, derive and simplify $\mathbb E[g_b]$ in terms of $p$. Then set $p=1/2$, calculate $\operatorname{Var}(g_0)$ and $\operatorname{Var}(g_2)$, and compare them. Here $g_0$ and $g_2$ use baselines $0$ and $2$, respectively.

*Hint:* You may use $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E[X])^2$.

### (c) (1.5 pts)
In this part, keep $p\in(0,1)$ general; the specialization $p=1/2$ in part (b) does not apply. Let a fixed critic have $V(s)=b$, $V(u)=1+e_u$, and $V(v)=3+e_v$. For the first transition, set $\delta=R_1+V(S_1)-V(s)$ and $g_{\rm AC}=\delta\,\partial_\theta\log\pi_\theta(A\mid s)$. Derive the expected actor-update direction $\mathbb E[g_{\rm AC}]$ and the difference $\mathbb E[g_{\rm AC}]-J'(\theta)$, expressing both in terms of $p,e_u,e_v$. Give the exact condition on $e_u,e_v$ for $\mathbb E[g_{\rm AC}]>0$. If $V(u)=4$ and $V(v)=2$, determine the sign of $\mathbb E[g_{\rm AC}]$.

### (d) (1 pt)
Set $\theta=0$, $V(s)=1$, $V(u)=4$, and $V(v)=2$. Observe the first transition $s\xrightarrow{R,R_1=0}v$. Using the same pre-update $\delta$ and step sizes $\alpha_\theta=\alpha_w=1/2$, compute one actor update $\theta^+=\theta+\alpha_\theta\delta\,\partial_\theta\log\pi_\theta(R\mid s)$ and one tabular critic update $V^+(s)=V(s)+\alpha_w\delta$. State whether the probability of $R$ increases or decreases.

## A2.2 | Advantage Estimation and PPO Clipping | 19,21 | 优势估计与 PPO 裁剪

At both states $s_0$ and $s_1$, there are two available actions, $R$ and $L$. Use the following complete episode collected under $\pi_{\rm old}$, with $\gamma=1$:
$$s_0\xrightarrow{A_0=R,\,R_1=0}s_1\xrightarrow{A_1=L,\,R_2=1}s_2=\bot.$$
The frozen critic has $V(s_0)=1$, $V(s_1)=2$, and $V(s_2)=0$. For $t=0,1$, define
$$\delta_t=R_{t+1}+V(s_{t+1})-V(s_t),\qquad\widehat A_t=\delta_t+\lambda\widehat A_{t+1},\quad\widehat A_2=0,\quad\lambda=\tfrac12,$$
and the critic target $y_t=V(s_t)+\widehat A_t$. Do not normalize the advantages. The old probabilities of both recorded actions are $1/2$.

For PPO, keep the episode, old probabilities, and advantages fixed. Write
$$r_t(\theta)=\frac{\pi_\theta(A_t\mid s_t)}{\pi_{\rm old}(A_t\mid s_t)},\qquad\ell(r,A)=\min\{rA,\operatorname{clip}(r,1-\epsilon,1+\epsilon)A\},\quad \epsilon=\tfrac15.$$
Here clip clamps its first argument to the stated interval. Maximize the actor objective $L^{\rm clip}=\tfrac12\sum_{t=0}^1\ell(r_t,\widehat A_t)$; omit entropy bonuses and critic-loss terms.

### (a) (1 pt)
Compute the GAE estimates $\widehat A_0,\widehat A_1$ and the critic targets $y_0,y_1$.

### (b) (1 pt)
For a fixed positive advantage $A>0$, derive expressions for $\ell(r,A)$ and $\partial\ell/\partial r$ as piecewise functions of $r$, for $r>0$. Repeat for a fixed negative advantage $A<0$. You do not need to evaluate the gradient at points where $\ell(r,A)$ is not differentiable.

### (c) (1.5 pts)
The following table gives the probabilities of the recorded actions under two candidate policies:

| Candidate | $\pi(A_0=R\mid s_0)$ | $\pi(A_1=L\mid s_1)$ |
|---|---|---|
| I | $3/4$ | $1/4$ |
| II | $1/4$ | $3/4$ |

For each candidate and each time step $t=0,1$, calculate $r_t$, $r_t\widehat A_t$, $\operatorname{clip}(r_t,4/5,6/5)\widehat A_t$, and $\ell(r_t,\widehat A_t)$. Present these quantities in a table with one row for each combination of candidate and time step. Compute $L^{\rm clip}$ for both candidates and identify which has the larger objective.

### (d) (1.5 pts)
Now restrict the policy to a single shared parameter $\theta$: $\pi_\theta(R\mid s_i)=p=e^\theta/(1+e^\theta)$ and $\pi_\theta(L\mid s_i)=1-p$ for $i=0,1$, with $\theta_{\rm old}=0$. Express $L^{\rm clip}$ as a piecewise function of $p\in(0,1)$ and compute $dL^{\rm clip}/d\theta\big|_{\theta=0}$. Find the range of $p\in(0,1)$ that maximize $L^{\rm clip}$, keeping the recorded episode, the probabilities under $\pi_{\rm old}$, and the advantage estimates from part (a) fixed.

*Hint:* The recorded actions differ, so $r_0=2p$ and $r_1=2(1-p)$.

## A2.3 | From RLHF to Direct Preference Optimization | 23,24,25 | 从偏好奖励到软标签 DPO

Fix a prompt $x$ and a finite set $\mathcal Y$ of complete responses. The reference policy satisfies $\pi_{\rm ref}(y\mid x)>0$ for every $y\in\mathcal Y$ and is held fixed. All logarithms are natural. A recorded preference $y_w\succ y_l$ compares two responses to the same prompt. The Bradley–Terry model is
$$P(y_w\succ y_l\mid x)=\sigma(r_w-r_l),\qquad\sigma(z)=\frac1{1+e^{-z}},$$
where $r_w=r(x,y_w)$ and $r_l=r(x,y_l)$ are reward scores.

### (a) (1 pt)
For one observed label $y_w\succ y_l$, write the negative log-likelihood $\ell_{\rm RM}(r_w,r_l)$ in terms of $r_w$ and $r_l$, and derive its partial derivatives $\partial\ell_{\rm RM}/\partial r_w$ and $\partial\ell_{\rm RM}/\partial r_l$. Evaluate the preference probability $P(y_w\succ y_l\mid x)$, the loss $\ell_{\rm RM}(r_w,r_l)$, and both partial derivatives at $r_w=\log 3$ and $r_l=0$.

### (b) (1 pt)
In parts (b)–(d), use a *soft preference target*: set the target probability of $y_w\succ y_l$ to $1-\varepsilon$, and the target probability of $y_l\succ y_w$ to $\varepsilon$, where $0<\varepsilon<1/2$ is fixed. The goal is for each predicted preference probability to approach its corresponding target probability. Let $z=r_w-r_l$. The weighted negative log-likelihood is
$$\ell_{\rm RM}^{\varepsilon}(z)=-(1-\varepsilon)\log\sigma(z)-\varepsilon\log\sigma(-z).$$
Derive and simplify $d\ell_{\rm RM}^{\varepsilon}/dz$. Using this derivative, find the unique value $z^*\in\mathbb R$ that minimizes $\ell_{\rm RM}^{\varepsilon}(z)$.

### (c) (1.5 pts)
Use the reward–policy parameterization
$$r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\rm ref}(y\mid x)}+c(x),\qquad\beta>0,$$
where $\pi_\theta$ has strictly positive probabilities and $c(x)$ is common to all responses to $x$. Define the margin $z_\theta=r_\theta(x,y_w)-r_\theta(x,y_l)$ and the preference probability $P_\theta=\sigma(z_\theta)$. First express $z_\theta$ in terms of $\pi_\theta$ and $\pi_{\rm ref}$. Use the single-pair soft-target DPO loss $\ell_{\rm DPO}^{\varepsilon}(\theta)=\ell_{\rm RM}^{\varepsilon}(z_\theta)$, i.e., part (b)’s reward-model loss expressed through the policy. Derive its gradient $\nabla_\theta\ell_{\rm DPO}^{\varepsilon}$ in terms of $P_\theta$ and the two log-policy gradients $\nabla_\theta\log\pi_\theta(y_w\mid x)$ and $\nabla_\theta\log\pi_\theta(y_l\mid x)$, holding the pair, reference policy, $\varepsilon$, and $\beta$ fixed.

### (d) (1.5 pts)
Use the loss in part (c) with $\varepsilon=1/3$, $\beta=1$, $\mathcal Y=\{y_w,y_l\}$, $\pi_{\rm ref}(y_w\mid x)=1/4$, and $\pi_{\rm ref}(y_l\mid x)=3/4$. Let $\pi_\theta(y_w\mid x)=e^\theta/(1+e^\theta)$ and $\pi_\theta(y_l\mid x)=1-\pi_\theta(y_w\mid x)$. At $\theta=0$, compute the margin $z_0$, the preference probability $P_0$, the loss $\ell_{\rm DPO}^{\varepsilon}(0)$, and $d\ell_{\rm DPO}^{\varepsilon}/d\theta\big|_{\theta=0}$. Compute the updated parameter $\theta^+$ after one gradient-descent step with step size $1/2$, and state whether the predicted preference probability increases or decreases. Explain this direction by comparing the predicted probability $P_0$ with the target probability $1-\varepsilon$.
