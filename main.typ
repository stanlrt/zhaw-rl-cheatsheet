#import "lib.typ": *

#import "@preview/algorithmic:1.0.7"
#import algorithmic: algorithm, algorithm-figure, style-algorithm
#show: style-algorithm

#show: cheatsheet.with(
  info: (
    title: "RL",
    authors: "Stanislas Laurent & Jonas Vonderhagen",
  ),
  layout: (
    font-size: 5.8pt
  )
)

#show math.equation.where(block: true): set align(left)

= Basics

#container[
  == Model approximation
  - State $S$: current coordinates
  - Action $A$: all possible moves from $S$
  - Proba $cal(P)$: proba of moving to $S'$ by performing $A$
  - Reward $R$: number received after transitioning to $S'$

  *Markov* property: future depends on current state $s$ only, not previous history, time-independent

  == Return & value
  - Cumulative Return $*G*_t & = r_(t+1) + gamma r_(t+2) + gamma^2 r_(t+3) + ... \
    & = "sum of future rewards"$ \
    $gamma$: discount factor. $approx 0$ myopic, $approx 1$ farsighted
  - *State-Value* function $V_pi (s)$ \
    \= expected return starting from $s$, following $pi$ \
    \= how good is $s$
  - *Action-Value* function $Q_pi (s, a)$ \
    \= expected return starting from $s$, doing $a$, following $pi$ \
    \= how good is it to do $a$ when I'm in $s$ and following $pi$
]

= Algorithm Families

#container[
  #image("compare_methods.png")

  #table(
    columns: 4,
    align: (left, left, left, left),
    
    [*Feature*], [*Dynamic Programming (DP)*], [*Monte Carlo (MC)*], [*Temporal Difference (TD)*],
    
    [*Model*], [Needs Environment Model ($cal(P), cal(R)$)], [*Model-Free* (Learns from experience)], [*Model-Free*],
    
    [*Update*], [*Bootstraps* (guess from guess)], [*No Bootstrapping* (uses actual $G_t$)], [*Bootstraps* (guess from guess)],
    
    [*Wait*], [Updates every state per iteration], [Must wait for *end of episode*], [Updates *every step* ($S_t -> S_(t+1)$)],
  )

  == Monte Carlo
  - No Bootstrapping: Update estimates based on actual total return $G$
  - Pro/cons: Unbiased estimates (on-policy)/ but high variance + wait for episode
  - not possible in any environment (long episodes)
  - Can be used for value-based or policy-based algos
  #image("MonteCarlo_Pseudo.png")
  $V_(k+1)^pi (s) arrow.l bb(E)[V_k^pi (s) + alpha(G - V_k^pi (s)) | s]$

  == Dynamic Programming
  - Bootstrapping: update estimates based on prev. estimates not waiting for final outcome
  - Pro/Cons: Optimal Policy guaranteed but expensive ()

  $V_(k+1)(s) arrow.l max_a sum_(s') P(s'|s,a)[R(s,a,s') + gamma V_k (s')]$

  == On/off-policy
  - *On-policy*: the update is done by using the action the agent actually chose (even if random exploration)
  - *Off-policy*: the update is done assuming the agent picked the best estimated action, even if it actually chose a random one
]

= Q-Learning

#container[
  Off-policy ($max_a$), TD control

  1. Init Q-Table at 0
  2. Use *$epsilon$*-greedy to select action (explore or exploit)
  3. Act, receive reward, and move to $s'$
  4. Calculate *TD error* and update $Q[s,a]$ (table)
  5. Loop back to _2._

  The correct path slowly propagates backward, one state at a time

  //TODO redo cleanly, Gemini says it will very likely come in the exam
  #image("q-learning-trace.png")
]

= Temporal Difference (TD) Mechanism

#container[
  Update guesses mid-episode without waiting for final result (e.g. reach treasure)

  - $Q(s, a) <- Q(s, a) + alpha times underbrace(overbrace([r + gamma max_(a') Q(s', a')), "TD Target") - Q(s, a)], "TD Error" (delta))$
  - *TD target*: new improved estimate, based on real reward we just got and discounted ($gamma$) future guess.
  - *TD error $delta$*: $"target" - "previous estimate"$, the gap between the old and new estimates. \
    $delta > 0$: outcome better than expected, $delta = 0$ agent learnt transition perfectly
  - *Learning rate *$alpha$: how much the TD error modifies the current estimate
]

= Policy-based RL

#container[
  - *Concept*: instead of learning a Value Function, we learn a proba distrib. (policy), that outputs the action depending on the state. 
  - *Policy function*: $pi_theta (s, a) = PP [a|s, theta]$
  - *Objective/score of policy*: $J(theta)$,
    equivalent to Expected Return $G$, how much return the policy gives us, *must be maximised*
  - *Advantages*: Better convergence, often $pi$ simpler than $V(s)$/$Q(s,a)$, effective in high-dim/continuous spaces, can learn stochastic policies
  - *Disadvantages*: local (not global) minima, policy eval. inefficient + high variance
  - *Requirements*: differentiable, outputs proba (0 to 1)
 
  == Gradient-based RL
  1. Initialise $theta$
  2. Loop
    1. Compute $nabla_theta J(theta)$
      $
      nabla J(theta) & \u{2250} space nabla bb(E)_pi [G mid(|) s, a] \
                     // & = space nabla sum_(a in cal(A)) [Q(s,a) dot pi(a mid(|) s)] \
                     // & = space prop sum_(a in cal(A)) [Q(s,a) dot pi(a mid(|) s)] \
                     // & = space prop sum_(a in cal(A)) [Q(s,a) dot pi(a mid(|) s) dot nabla ln pi(a mid(|) s)]  
                     & = space prop bb(E)_pi [G dot nabla ln (pi(a mid(|) s))]
       $  
       - $nabla ln (pi(a mid(|) s))$ gives the direction that increases the proba of taking $a$ when in state $s$
       - $G$ / $ Q(s,a)$ is the weight. If the reward return is high, we take a big step in the direction. If it's negative, we go in the opposite direction to make $a$ less likely (avoid it).
       - $bb(E)$ is the average of the many samples we observed (we can't observe all)
    2. Update: $theta arrow.l theta + alpha nabla_theta J(theta) $

  _Unvisited states don’t affect the gradient_

  == REINFORCE (On-Policy)
  - *MC-based*, policy needs to be differentiable (NN/logistic)
  1. Initialise parameters $theta$ arbitrarily
  2. Loop for each episode:
    1. Generate trajectory following $pi(a mid(|) s, theta)$
    2. for each step in episode $t <- 0,1,2,.. T:$
      1. Estimate return: $G arrow.l sum_(k=t+1)^T = gamma^(k-t-1) r_k$
      2. Update parameters $theta$: $theta arrow.l theta + alpha gamma^t G nabla_pi (a mid(|) s, theta)$ 
      $nabla ln pi(a|s, theta) = vec(s - s pi(theta^T s), -s pi(theta^T s))$
]

= A2C - Actor-Critic

#container[
- *Goal:* Learn Policy $(pi_theta)$ and Value $(V_w)$ simultaneously.
- *Advantage* $(delta)$: Using a baseline $(V)$ to reduce variance/instability.
- *n-step-Approach*: looking ahead multiple steps (s, r) to not wait for entire episode

== The Algorithm:
1. Initialise $theta$ and $w$ arbitrarily
2. loop for each episode:
  3. Initialise $I <- 1, t <- 0, and s$
  4. While $s eq.not$ terminal:
    5. *Action:* $a tilde pi(s, theta)$, get $s', r $ *(Actor acts)*
    6. *Adv:* $delta = underbrace(G_(t:t+n), "Target") - underbrace(V(s, w), "Baseline")$ ($G_(t:t+n) = underbrace((sum_(k=0)^(n-1) gamma^k r_(t+k+1) + gamma^n V_(t+n)), "n-step Target")$)
    7. *Critic Update:* $w arrow.l w + alpha_w delta nabla V(s) $ *(Minimize prediction error)*
    8. *Actor Update:* $theta arrow.l theta + alpha_theta I delta nabla_pi (a|s)$ *(Reinforces good actions)*
  9. *Next:* $I arrow.l gamma I, s arrow.l s'$
]

= Action Selection & Exploration/exploitation

#container[
  // Core Concept
  *Trade-off:* Balancing trial of new actions (Exploration) vs. maximising known rewards (Exploitation).
  
  // Strategies Table
  #table(
    columns: (auto, 1fr),
    inset: 01pt,
    stroke: none,
    row-gutter: 0.5em,
    align: (left, left),
    [*1. Greedy*], [$a = op("argmax")_a Q(s,a)$ (linear total regret)],
    
    [*2. $epsilon$-Greedy*], [$epsilon arrow$ Random, $1-epsilon arrow$ Greedy (linear total regret)],
    
    [*3. Decaying $epsilon$*], [Annealing: Explore early $arrow$ Exploit late (logarithmic asymptotic total regret)],
    
    [*4. Softmax*], [$P(a) = (e^(Q(s,a)\/tau))/(sum_(b in cal(A)) e^(Q(s,b)\/tau))$. $tau arrow.t$ Random, $tau arrow.b$ Greedy \
    *Probability Matching:* Proba a / expect. award a],
    
    [*5. UCB*], [$a_t = op("argmax")_(a in cal(A)) hat(Q)_t (s, a) + hat(U)_t (s, a)$ \
    *Optimism:* favour uncertain actions (low $N ->$ high $hat(U)_t (s, a)$)]
  )
  
== Benefits
- *$epsilon$-Greedy*: Simple but Inefficient; explores "bad" & "promising" actions equally.
- *Softmax*: Focuses exploration on promising actions.
- *UCB*: Systematic exploration of the unknown ("optimism").

== Regret (Opportunity Loss) in RL
- *Definition:* Measures loss vs. the optimal action.
  - *Instant Regret* $(l_t)$: Loss at one step $t$. $l_t = V^*(s) - Q(s,a)$ ($l_t = bb(E)[V^*(s_t) - Q^pi (s_t, a_t)]$).
  - *Total Regret* $(L_t)$: Cumulative loss over time. $L_t = sum l_t$ ($L_t = bb(E)[sum_(tau=1)^t V^*(s_tau) - Q^pi (s_tau, a_tau)]$).

- *Key Goal:* Maximise Cumulative Reward $equiv$ Minimise Total Regret.

- *Strategy Comparison:*
  - *Linear Regret:* $epsilon$-Greedy (constant $epsilon$) keeps exploring forever $arrow$ regret grows linearly (bad).
  - *Logarithmic Regret:* Decaying $epsilon$-Greedy reduces exploration $arrow$ regret grows slowly (good).
]

= Model Based vs Model Free

#container[
  - Experience $->$ learn model $->$ plan value-function / policy
  - *Advantage*: Learn model by supervised learning methods, reason about model uncertainty
  - *Disadvantage*: Need learn model + approx. value/policy $->$ 2 source approximation error
]

#image("Algorithms.png")