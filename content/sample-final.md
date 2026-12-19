# Sample Final Examination

CSC6129 Reinforcement Learning · December 20, 2026 · 2:00–4:00 p.m. · Liwen Hall

**Sample Questions with Answers and Derivations**

**About this sample paper.** This abbreviated sample illustrates true-or-false, single-choice, and multiple-choice questions, short calculations, and multi-part problems with derivations or written explanations. The actual final examination has five questions totaling 100 points and follows the instructions below.

- Write your **name** and **student ID** on the answer paper. Label each answer with its question number and part.
- You have **two hours**. **No calculators or cheat sheets are allowed.** Leave answers as exact fractions or simplified radicals (e.g., $\sqrt{2}/2$) where applicable.

## Question 1 [12 points]: Basic concepts (sample formats)

For each part of Question 1, give your answer directly. You *do not* need to justify it.

### (a) [2 points] | 17
To estimate the policy gradient, REINFORCE requires the agent to know the environment’s transition probabilities. *(True or false)*

#### Short
False.

#### Detail
REINFORCE draws episodes under the current policy. It computes each observed return $G_t$ and weights the score $\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ by that return, with the appropriate time discount. Environment transitions are sampled. Their probabilities are never needed in this update.

### (b) [3 points] | 23
In the Bradley–Terry preference model used in RLHF, a reward model assigns score $r_w$ to the preferred response $y_w$ and score $r_l$ to the rejected response $y_l$ for the same prompt $x$. If $r_w=r_l$, what is the predicted preference probability $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$?

A. $0$<br>
B. $1/4$<br>
C. $1/2$<br>
D. $1$

*(Single choice)*

#### Short
C. $1/2$.

#### Detail
The model uses the difference between the two scores. Here $r_w-r_l=0$, so $\sigma(0)=1/(1+e^0)=1/2$. The label indicates the recorded preference, while the probability measures the model’s prediction.

### (c) [4 points] | 21,24
Consider PPO with clipping interval $[1-\epsilon,1+\epsilon]$ ($\epsilon>0$) and per-step objective $\ell_t^{\rm clip}=\min\{r_t\widehat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\widehat A_t\}$, where $r_t=\pi_\theta(A_t\mid S_t)/\pi_{\rm old}(A_t\mid S_t)$. Which statements are true?

A. When $\pi_\theta=\pi_{\rm old}$, the probability ratio is $r_t=1$.<br>
B. If $\widehat A_t>0$, increasing $r_t$ above $1+\epsilon$ continues to increase $\ell_t^{\rm clip}$.<br>
C. If $\widehat A_t<0$, the clipped objective discourages increasing $r_t$ above $1$.<br>
D. In PPO-based RLHF, $\pi_{\rm ref}$ and $\pi_{\rm old}$ are always the same policy.

*(Multiple choice; select all that apply)*

#### Short
A and C.

#### Detail
**A.** The recorded action has positive old probability. Equal numerator and denominator give $r_t=1$.

**B.** When $\widehat A_t>0$, taking the smaller product gives $\widehat A_t\min(r_t,1+\epsilon)$. The objective stays at $(1+\epsilon)\widehat A_t$ above the upper bound.

**C.** For $\widehat A_t<0$, multiplication reverses the order. The minimum becomes $\widehat A_t\max(r_t,1-\epsilon)$. For every $r_t>1$ its slope is $\widehat A_t<0$, including beyond $1+\epsilon$. Maximization therefore discourages the increase.

**D.** The reference anchors the KL penalty and can remain fixed throughout training. The old policy generated this rollout batch and can change at the next collection step. Equality at initialization does not imply permanent equality.

### (d) [3 points] | 13
A scalar linear value function is $\hat v(s,w)=w\,x(s)$ with $x(A)=1$ and $x(B)=2$. Starting from $w=1$, a visit to $A$ observes complete return $G=3$. Using gradient Monte Carlo on the loss $\ell(w)=\tfrac12[G-\hat v(A,w)]^2$ with step size $\alpha=1/2$, what is the updated weight $w^+$, and what is the new prediction $\hat v(B,w^+)$? *(Two numbers, updated weight then new prediction at B)*

#### Short
$(2,4)$.

#### Detail
At $A$, the prediction is $1\cdot1=1$. Since the sampled return is fixed,
$$\ell'(w)=-[G-wx(A)]x(A),\quad\ell'(1)=-(3-1)\cdot1=-2.$$
Gradient descent gives $w^+=1-\tfrac12(-2)=2$. Both states use this same parameter, so the new prediction at $B$ is $2\cdot2=4$.

## Question 2 [10 points]: Value iteration (sample longer problem)

Consider an episodic chain MDP with two nonterminal states $s_0,s_1$, terminal state $\bot$ (with $V_k(\bot)=0$), and discount $\gamma=\tfrac12$. The table gives the next state and immediate reward for each action. In synchronous value iteration, all states are updated simultaneously in each sweep using only the previous sweep’s values $V_k$.

| State | Action | Next state | Reward |
|---|---|---|---|
| $s_0$ | Quit | $\bot$ | $1$ |
| $s_0$ | Continue | $s_1$ | $0$ |
| $s_1$ | Quit | $\bot$ | $1$ |
| $s_1$ | Continue | $\bot$ | $8$ with prob. $1/2$, $0$ with prob. $1/2$ |

### (a) [3 points] | 8,9
Write the synchronous value-iteration updates for $V_{k+1}(s_0)$ and $V_{k+1}(s_1)$ in terms of $V_k(s_0)$ and $V_k(s_1)$. *(Two update equations)*

#### Short
$$V_{k+1}(s_0)=\max\{1,\tfrac12 V_k(s_1)\}.$$
$$V_{k+1}(s_1)=\max\{1,4\}=4.$$

#### Detail
For each action first compute $\mathbb E[R+\tfrac12 V_k(S')\mid s,a]$, then maximize over actions. Quit always gives $1$ because it terminates. Continue at $s_0$ gives $0+\tfrac12 V_k(s_1)$. Continue at $s_1$ terminates with mean reward $\tfrac12(8)+\tfrac12(0)=4$. Thus the two maxima are $\max\{1,\tfrac12 V_k(s_1)\}$ and $\max\{1,4\}$. No transition leads to $s_0$, so its old value never appears.

### (b) [4 points] | 9
Starting from $V_0(s_0)=V_0(s_1)=0$, perform two synchronous sweeps of value iteration to compute $(V_1(s_0),V_1(s_1))$ and $(V_2(s_0),V_2(s_1))$. *(Two pairs of values, sweep 1 then sweep 2)*

#### Short
$V_1=(1,4)$ and $V_2=(2,4)$.

#### Detail
Use state order $(s_0,s_1)$. Sweep 1 reads only $(0,0)$, giving $V_1(s_0)=\max\{1,0/2\}=1$ and $V_1(s_1)=\max\{1,4\}=4$. In particular, the new $4$ cannot enter the first update yet.

Sweep 2 reads $(1,4)$. Now $V_2(s_0)=\max\{1,4/2\}=2$ and $V_2(s_1)=4$. Thus the two requested pairs are $(1,4)$ and $(2,4)$.

### (c) [3 points] | 8,9
Find the greedy policy with respect to $V_2$ and perform one additional synchronous sweep to compute $(V_3(s_0),V_3(s_1))$. Then find the greedy policy with respect to $V_3$, and state the optimal policy $\pi_*$. *(Greedy policy for $V_2$, sweep-3 values, greedy policy for $V_3$, and optimal policy)*

#### Short
Greedy for $V_2$ chooses Continue in both states. $V_3=(2,4)$. Greedy for $V_3$ and $\pi_*$ both choose Continue in both states.

#### Detail
At $s_0$, the two scores are $1$ and $\tfrac12(4)=2$. At $s_1$, they are $1$ and $4$. Continue wins both comparisons. Taking the maxima gives $V_3=(2,4)=V_2$, so the comparisons are unchanged.

To check optimality directly, $s_1$ must terminate after this action and its best possible expected reward is $4$. At $s_0$ the best continuation is therefore worth $2>1$. Both bounds are attained by Continue, proving the claimed policy is optimal.

## Question 3 [10 points]: Learning from editors’ preferences

A team is training a model to summarize news articles. For each article, an editor reads three candidate summaries and selects a single best summary for accuracy and concision. The editor leaves the other two unordered.

### (a) [3 points] | 23
For one article, the editor selects summary $B$ from candidates $A$, $B$, and $C$. Which pairwise preferences can the team record from this choice? Which pair would require another judgment? *(Two preferences and one unresolved pair)*

#### Short
$B\succ A$ and $B\succ C$. The pair $(A,C)$ is unresolved.

#### Detail
Picking a unique winner places it above each alternative. Both $B\succ A\succ C$ and $B\succ C\succ A$ are compatible with this observation. Neither the order nor a tie between $A$ and $C$ follows from the data.

### (b) [3 points] | 23,24,25
Which model is trained directly on the recorded preference pairs in PPO-based RLHF and in standard offline DPO? *(One model name per method)*

#### Short
PPO-based RLHF trains the reward model. Offline DPO trains the policy (language model).

#### Detail
In PPO-based RLHF, the pairwise likelihood depends on the two reward scores, so optimizing that likelihood trains the reward model. Its scores then supply feedback for policy rollouts. In DPO, the pairwise likelihood is written in terms of the policy’s log probabilities relative to a frozen reference. Differentiating the pair loss therefore updates the policy directly.

### (c) [4 points] | 23,25
For two new articles, editors provide full rankings with no ties. They rank three summaries for the first article and four for the second. The team uses every pair within each ranking. The pairwise DPO losses sum to $3$ for each article. How many pairs does each article contribute, and what is its mean loss per pair? *(Pair count and mean loss for each article)*

#### Short
First article: $3$ pairs, mean $1$. Second article: $6$ pairs, mean $1/2$.

#### Detail
There are $n(n-1)$ ordered choices of two distinct summaries. Each unordered pair occurs twice, and a full ranking fixes one preferred direction. Hence the count is $n(n-1)/2$. The first ranking gives $3\cdot2/2=3$ pairs with mean $3/3=1$. The second gives $4\cdot3/2=6$ pairs with mean $3/6=1/2$.
