#import "lib.typ": *

#show: cheatsheet.with(
  info: (
    title: "RL",
    authors: ("Stanislas Laurent", "Jonas Vonderhagen"),
  ),
  layout: (
    font-size: 5.8pt
  )
)

#show math.equation.where(block: true): set align(left)

= Environment, model & agent

#container[
  == Markov Decision Process environment
  - State $S$: current coordinates
  - Action $A$: all possible moves from $S$
  - Proba $cal(P)$: proba of moving rom $S$ to $S'$ by performing $A$
  - Reward $R$: number received after transitioning to $S'$

  *Markov property*: future depends on current state $s$ only, not previous history or current time step

  == Return & value
  - Cumulative *Return* $G_t & = r_(t+1) + gamma r_(t+2) + gamma^2 r_(t+3) + ...$ \
    "sum of future rewards based on current situation" \
    $gamma$: discount factor. $approx 0$ myopic, $approx 1$ farsighted
  - *State-Value* function $V_pi (s_t) = EE_pi lr([underbrace(r_(t+1), "reward s > s'") + underbrace(gamma V_pi (s_(t+1)), "discount. val of next state")], size: #40%)$ \
    \= expected return starting from $s$, following $pi$ \
    \= how good is $s$
    \ (Bellman equation)
  - *Action-Value* function $Q_pi (s, a)$ \
    \= expected return starting from $s$, doing $a$, following $pi$ \
    \= how good is it to do $a$ when I'm in $s$ and following $pi$
  - Estimating $Q(s,a)$ is required for Model-Free Control because it allows the agent to select the best action ($op("argmax")_a Q$) directly without needing the environment's transition model,.

  == Model Based vs Model Free
  - *Model-free*: agent does not know $cal(P)$
  - *Model-based*: agent knows $cal(P)$ but must still find optimal strategy
  - Experience $->$ learn model $->$ plan value-function / policy
  - *Pros*: Learn model by supervised learning methods, reason about model uncertainty
  - *Cons*: Need learn model + approx. value/policy $->$ 2 source approximation error

  == Episode, time-step, epoch
  - *Episode*: full trajectory from start to terminal state
  - *Time-step*: move to a new state
  - *Epoch*: for deep-learning algos, full pass over the Replay Buffer

  == Offline vs online training
  - *Offline:* agent does not interact with real env. but with pre-recorded histories
    - *Pros*: safe (no real patients), easy human review, data util
    - *Cons*: agent might not learn how to handle non-recorded situations, if data is poor agent might not find good policies

  == On/off-policy
  - *On-policy*: the update is done by using the action the agent actually chose (even if random exploration)
  - *Off-policy*: the Target Policy (the one being learned, e.g., greedy) is different from the Behaviour Policy (the one generating data, e.g., historical doctor records or epsilon-greedy).
]

= Algorithm Families

#container[
  #image("compare_methods.png", width: 92.14%)

  #table(
    columns: 4,
    align: (left, left, left, left),
    [*Feature*], [*Dynamic Programming*], [*Monte Carlo*], [*Temporal Difference*],
    [*Model*], [Needs $cal(P), cal(R)$], [Model-Free], [Model-Free],
    [*Update*], [*Bootstraps* (guess from guess)], [*No Bootstrapping* (uses actual $G_t$)], [*Bootstraps* (guess from guess)],
    [*Wait*], [Updates every state per iteration], [Must wait for *end of episode*], [Updates *every step* ($S_t -> S_(t+1)$)],
    [*Bias/variance*], [High/low], [Low/high]
  )

  == Monte-Carlo
  - *Concept:* Complete whole trajectory (episode) until terminal state before updating the policy (DFS-like)
  - *No Bootstrapping*: Update estimates based on actual total return $G$
  - *Not possible in all env*: if trajs are too long or there is no terminal state
  - Can be used *both for value-based or policy-based* algos
  - *On-policy* follows the agent's policy to build the trajs
  - *Pro/cons*: Unbiased estimates (on-policy)/ but high variance + wait for episode
  // #image("MonteCarlo_Pseudo.png") WRONG

  ```text
Init V(s) arbitrarily (e.g., 0 for all s)
Init Returns(s) as empty list for each state

Repeat for each episode:
    Generate a complete episode using policy π:
        s0, a0, r1, s1, a1, r2, ..., sT (terminal)
    
    For each state st visited in the episode:
        Compute return: Gt = sum_{k=t+1 to T} r_k * γ^(k-t-1) 
        Append Gt to Returns(st)
        V(st) ← average of all returns in Returns(st)
  ```
  
  $V_(k+1)^pi (s) arrow.l bb(E)[V_k^pi (s) + alpha(G - V_k^pi (s)) | s]$

  == Dynamic Programming
  - *Concept*: Use model to obtain real values, backtrack from them. Try all trajectories (BFS-like)
  - *Bootstrapping*: update estimates based on prev. estimates not waiting for final outcome
  - *Optimal Policy guaranteed*: uses real values bc *model-based*
  - *Cons*: Expensive, curse of dim, might not be possible to put env. back into previous state to try all trajs

  ```text
Init V(s) arbitrarily (e.g., 0 for all s)
Set threshold t (small positive number for convergence)

Repeat until Δ < t:
    Δ ← 0
    For each state s:
        v ← V(s)
        V(s) ← max_a sum_{s'} P(s'|s,a)[r(s,a,s') + γV(s')]
        Δ ← max(Δ, |v - V(s)|)
  ```

  // $V_(k+1)(s) arrow.l max_a sum_(s') P(s'|s,a)[R(s,a,s') + gamma V_k (s')]$ \
  $V_k^* (s) = max_a sum_(s') underbrace(P(s' | s, a), "transition proba") lr((underbrace(r_(t+1), "reward s > s'") + gamma underbrace(V_(k-1)^* (s'), "precalc. val of s'")), size: #40%)$

  == Temporal Difference (TD)
  Update guesses mid-episode without waiting for final result (e.g. reach treasure)

  - $Q(s, a) <- Q(s, a) + alpha times underbrace(overbrace([r + gamma max_(a') Q(s', a')), "TD Target") - Q(s, a)], "TD Error" (delta))$
  - *TD target*: new improved estimate, based on real reward we just got and discounted ($gamma$) future guess.
  - *TD error $delta$*: $"target" - "old estimate"$, the gap between the old and new estimates. \
    $delta > 0$: outcome better than expected, $delta = 0$ agent learnt transition perfectly
  - *Learning rate *$alpha$: how much the TD error modifies the current estimate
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

  0. Env: $S_1 arrow.l.r S_2 arrow.l.r S_3 arrow.l.r "Goal (+1)" space space alpha = 0.1 space space gamma = 0.9$
  1. Init all $Q(s,a) = 0$
  2. Episode 1: Agent does $S_3 arrow.r "Goal"$\
     $ Q(S_3, "Right") arrow.l 
      underbrace(0, "Old val") + 
      underbrace(0.1, alpha) lr([
        underbrace(1, r) + 
        underbrace(0.9, gamma) dot
        underbrace(0, max_a' Q(s', a')) - 
        underbrace(0, "Old val")]
      , size: #40%) = bold(0.1) 
      $
    3. Episode 2: Agent does $S_2 arrow.r S_3$\
       $ Q(S_2, "Right") arrow.l 
  underbrace(0, "Old val") + 
  underbrace(0.1, alpha) lr([
    underbrace(0, r) + 
    underbrace(0.9, gamma) dot
    underbrace(0.1, max_a' Q(S_3, a')) - 
    underbrace(0, "Old val")
  ], size: #40%) = bold(0.009) $

      _Note: even if the agent went left, the update would still use $0.1$ since it's the highest neighbouring Q-val _

  // #image("q-learning-trace.png")
]

= Policy-based RL

#container[
  - *Concept*: instead of learning a Value Function, we learn a proba distrib. (policy), that outputs the action depending on the state. 
  - *Policy function*: $pi_theta (s, a) = PP [a|s, theta]$
    - *Requirements*: differentiable, outputs proba (0 to 1)
  - *Objective/score of policy*: $J(theta)$,
    equivalent to Expected Return $G$, how much return the policy gives us, *must be maximised*
  - *Advantages*: Better convergence, often $pi$ simpler than $V(s)$/$Q(s,a)$, effective in high-dim/continuous spaces, can learn stochastic policies
  - *Disadvantages*: local (not global) minima, policy eval. inefficient + high variance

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
  - *MC-based*, but *on-policy* (no random sampling). Policy needs to be differentiable (NN/logistic).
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
  - *Concept:* Use the Critic (learned value function) to rate the decision by the Actor (policy function) *at every step*
  - *Advantage* $(delta)$: Using a baseline $(V)$ to reduce variance/instability, and simultaneity for faster learning.
  - *n-step-Approach*: looking ahead multiple steps (s, r) to not wait for entire episode. + "Ground truth" replace inaccurate estimations, - wait for gathering estimations

  == REINFORCE with advantage + n-step
  1. Initialise $theta$ and $w$ arbitrarily
  2. loop for each episode:
    3. Initialise $I <- 1, t <- 0, and s$
    4. While $s eq.not$ terminal:
      5. *Action:* $a tilde pi(s, theta)$, get $s', r $ *(Actor acts)*
      6. *Adv:* $
          delta = underbrace(G_(t:t+n), "Target") - underbrace(V(s, w), "Baseline")$
      7. *Critic Update:* $w arrow.l w + alpha_w delta nabla V(s) $ *(Minimise prediction error)*
      8. *Actor Update:* $theta arrow.l theta + alpha_theta gamma^t delta nabla_pi (a|s)$ *(Reinforces good actions)*
    9. *Next:* $s arrow.l s'$

  == N-step Temporal Difference *$G_(t:t+n)$*
  1. Generate next $n$ steps in traj.
  2. Sum the discounted rewards \
     $G_(t:t+n) := underbrace(r + gamma r' + dots + gamma^(n-1) r_(n-1), "discounted return of next n steps") + gamma^n underbrace(Q(s_n, a_n), "rest of traj")$
  3. Update $Q(s_t, a_t) arrow.l Q(s_t, a_t ​) + α(G_(t : t + n) ​ − Q(s_t , a_t))$

  _Note: we store the rewards in a sliding window buffer, but not the Q function_
]

= Action Selection & Exploration/exploitation

#container[
  // Core Concept
  *Trade-off:* Balancing trial of new actions (Exploration) vs. maximising known rewards (Exploitation).

  == Regret (Opportunity Loss)
  - *Instant Regret* $(l_t)$: Loss at one step $t$.  \
    $l_t = bb(E) lr([underbrace(V^*(s_t), "opti ret. at s") - Q_pi (s_t, a_t)], size: #40%)$
  - *Total Regret* $(L_t)$: Cumulative loss over time. \
    $L_t = sum l_t = bb(E)[sum_(tau=1)^t V^*(s_tau) - Q_pi (s_tau, a_tau)]$
  - *Key Goal:* Maximise Cumulative Reward $equiv$ Minimise Total Regret.
  - *Strategy Comparison:*
    - *Linear Regret:*  We keep exploring forever $arrow$ regret grows linearly (bad).
    - *Logarithmic Regret:* We reduce exploration $arrow$ regret grows slowly (good).

  == Strats
  #v(-0.2cm)
  
  #table(
    columns: (auto, 1fr),
    inset: 01pt,
    stroke: none,
    row-gutter: 1em,
    align: (left, left),
    [*Greedy*], [$a = op("argmax")_a Q(s,a)$ #h(1.85cm) (linear total regret)],
    
    [*$epsilon$-Greedy*], [$epsilon arrow$ Random, $1-epsilon arrow$ Greedy #h(1cm) (linear total regret)],
    
    [*Decaying $epsilon$*], [Annealing: Explore early $arrow$ Exploit late #h(0.4cm) (log total regret)],
    
    [*Softmax*], [$P(a) = (e^(Q(s,a)\/tau))/(sum_(b in cal(A)) e^(Q(s,b)\/tau))$. $tau arrow.t$ Random, $tau arrow.b$ Greedy \
    *Probability Matching:* Proba a / expect. award a],
    
    [*UCB*], 
    [
      $a_t = op("argmax")_(a in cal(A)) underbrace(hat(Q)_t (s, a), "curr. estimation") + underbrace(hat(U)_t(s, a), "bonus due too low visit count")$
      
      *Optimism:* give high bonus to less familiar actions/states, \ $arrow.b N -> space arrow.t hat(U)_t (s, a)$ \
      $N_t(s,a) eq.def "how many times" s "was visited"$
    ]
  )
  
  == Benefits
  - *$epsilon$-Greedy*: Simple but Inefficient; explores "bad" & "promising" actions equally.
  - *Softmax*: Focuses exploration on promising actions.
  - *UCB*: Know entire state space $->$ optimal policy, increased confidence about state return, good coverage while still trusting policy
]

= Improve Value-/Policy Optimization Algos

#container[
  == Double-Q-Learning
  - *Problem*: Bias: Q chooses states based on own expectations
  - *Solution*: Decouple Q we learn from Q we act on $->$ reduce noise, "doublecheck" single bad experience $->$ more stable, faster learning
  1. Initialise $Q_1(s,a), Q_2(s,a)$
  2. Loop for each episode:
    3. $epsilon$-greedy $Q_1+Q_2$$->a$; break ties randomly *(combined knowledge)*
    4. take action $a$; observe $s', r = R(s,a,s)$ *(environment reward)*
    5. proba 0.5: (actor: $Q_1$, evaluator: $Q_2$)
      $
      Q_1(s, a) arrow.l Q_1(s, a) + alpha(r +gamma Q_2(s', op("argmax")_(a_s) Q_1(s', a_s)) - Q_1(s, a))
      $
    6. else: (actor: $Q_2$, evaluator: $Q_1$)
      $
      Q_2(s, a) arrow.l Q_2(s, a) + alpha(r +gamma Q_1(s', op("argmax")_(a_s) Q_2(s', a_s)) - Q_2(s, a))
      $
    7. $s <- s'$
  8. while $s eq.not$ terminal
  
  == Other Options
  - *Delayed Q-Learning*: Gather multiple r samples for same $(s,a)$ $->$ avg $->$ filter noise, circumvent outliers in proba. envirs. $->$ + accuracy, - slower
  - *Opposition Learning*: Go against policy in early training $->$ avoid local optima through type of exploration
  == MC with Importance Sampling
  - *Goal*: *Off-Policy*: Act on policy *$b$* to learn policy *$pi$*
  - *Importance Sampling Ratio $rho$*: estim. likelihood of $b$-sequence under $pi$, environment probas cancel out: $product (pi(a|s))/(b(a|s))$

  === Off-Policy MC Control
  
  *Initialise:* $Q(s,a) in RR$ arbitrarily $forall s in S, a in cal(A)(s)$; $C(s,a) arrow.l 0$; $pi(s) arrow.l op("argmax")_a Q(s,a)$
  
  *Loop Forever (each episode):*
  
  1. Select behaviour policy $b$ (soft, covers all actions $pi$ might take)
  2. Generate episode using $b$: $S_0, A_0, R_1, ..., S_(T-1), A_(T-1), R_T$
  3. $G arrow.l 0$, $W arrow.l 1$
  4. *For* $t = T-1, T-2, ..., 0$: \
    $G arrow.l gamma G + R_(t+1)$ *(Accumulate Return)*

    $C(S_t, A_t) arrow.l C(S_t, A_t) + W$ *(Sum Weights)*
    
    $Q(S_t, A_t) arrow.l Q(S_t, A_t) + W/(C(S_t, A_t)) [G - Q(S_t, A_t)]$ *(Update value)*
    
    $pi(S_t) arrow.l op("argmax")_a Q(S_t, a)$ *(Improve Policy)*
    
    *If* $A_t eq.not pi(S_t)$ *then break*
    
    $W arrow.l W dot 1/(b(A_t|S_t))$
]

MC better for complex, long games (chess, go...). QL better for robotics.
//TODEL
#image("Algorithms.png")