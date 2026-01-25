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
  - Reward $cal(R)$: number received after transitioning to $S'$

  *Markov property*: future depends on current state $s$ only, not previous history

  == Return & value
  - Cumulative *Return* $G_t & = r_(t+1) + gamma r_(t+2) + gamma^2 r_(t+3) + ...$ \
    "sum of future rewards based on current situation" \
    $gamma$: discount factor. $approx 0$ myopic, $approx 1$ farsighted
  - *State-Value* function $V_pi (s_t) = EE_pi lr([underbrace(r_(t+1), "reward s > s'") + underbrace(gamma V_pi (s_(t+1)), "discount. val of next state")], size: #40%)$ \
    \= expectation of all possible actions from state $s$, weighted by $pi$'s proba of choosing those actions \
    \= how good is $s$
    \ (Bellman equation)
  - *Action-Value* function $Q_pi (s, a) = E_pi [G_t|S_t=s,A_t=a]$ \ 
    \= expected return starting from $s$, doing $a$, following $pi$ \
    \= how good is it to do $a$ when I'm in $s$ and following $pi$
  - Estimating $Q(s,a)$ is required for Model-Free Control because it allows the agent to select the best action ($op("argmax")_a Q$) directly without needing the environment's transition model,.

  == Model Free vs Model Based
  - *Model-free*: agent does not know $cal(R)$ and $cal(P)$, it learns directly from interactions with the env
  - *Model-based*: 
    1. Use supervised learning to approximate $cal(R)$ and $cal(P)$
    2. Use planning algos to find the policy (value iteration, policy iteration, tree search, DP...)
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
  *MC*: complex, long games (chess, go...$->$ sparse rewards at the end). *TD/Q*: robotics (require immediate feedback, continuous envs..
  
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

  #image("compare_methods.png", width: 90%)

  #table(
    columns: 4,
    align: (left, left, left, left),
    [*Feature*], [*Dynamic Programming*], [*Monte Carlo*], [*Temporal Difference*],
    [*Model*], [Needs $cal(P), cal(R)$], [Model-Free], [Model-Free],
    [*Update*], [*Bootstraps* (guess from guess)], [*No Bootstrapping* (uses actual $G_t$)], [*Bootstraps* (guess from guess)],
    [*Wait*], [Updates every state per iteration], [Must wait for *end of episode*], [Updates *every step* ($S_t -> S_(t+1)$)],
    [*Bias/variance*], [High/low], [Low/high]
  )
]

= Q-Learning

#container[
  *Off-policy* ($max_a$), model free, TD control $->$ it directly learns from the environment using temporal difference. No continuous action spaces.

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
  - *Pros*: Better convergence, often $pi$ simpler than $V(s)$/$Q(s,a)$, effective in high-dim/continuous spaces, can learn stochastic policies
  - *Cons*: local (not global) minima, policy eval. inefficient + high variance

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

  _Unvisited states don’t affect the gradient. \ Exploration is ensured bc it samples from the proba distrib, which means even unlikely actions get randomly picked \ Why ln trick? Allows agent to update $pi$ using real samples trajs, rather than knowing the derivative of the entire environment_

  #colbreak()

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
  - *Advantage* $(delta)$: Using a baseline $(V)$ to reduce variance/instability, and simultaneity for faster learning $->$ *how much better than average?*.
  - *n-step-Approach*: looking ahead multiple steps (s, r) to not wait for entire episode. + "Ground truth" replace inaccurate estimations, - wait for gathering estimations

  == REINFORCE with baseline, advantage + n-step
  1. Initialise $theta$ and $w$ arbitrarily
  2. loop for each episode:
    1. Initialise $I <- 1, t <- 0, and s$
    2. While $s eq.not$ terminal:
      1. *Action:* $a tilde pi(s, theta)$, get $s', r $ *(Actor acts)*
      2. *Adv:* $
          delta = underbrace(G_(t:t+n), "Target") - underbrace(V(s, w), "Baseline")$ #h(1fr) ($A(s,a) = Q(s,a) - V(s)$)
      3. *Critic Update:* $w arrow.l w + alpha_w delta nabla V(s) $ *(Minimise prediction error)*
      4. *Actor Update:* $theta arrow.l theta + alpha_theta gamma^t delta nabla_pi (a|s)$ *(Reinforces good actions)*
      5. *Next:* $s arrow.l s'$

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
    $l_t = bb(E) lr([underbrace(V^*(s_t), "opti return at s") - Q_pi (s_t, a_t)], size: #40%)$ _Note: $V^*$ is not an average of all actions_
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
    [*Greedy*], [$a = op("argmax")_a Q(s,a)$ #h(1fr) (linear total regret)],
    
    [*$epsilon$-Greedy*], [$epsilon arrow$ Random, $1-epsilon arrow$ Greedy #h(1fr) (linear total regret)],
    
    [*Decaying $epsilon$*], [Annealing: Explore early $arrow$ Exploit late #h(1fr) (log total regret)],
    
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

= Improve Value- & Policy-Optimisation Algos

#container[
  == Reduce Q-Learning bias
  === Double-Q-Learning
  - *Goal*: Solve Q's maximisation bias  (Q chooses largest value, favouring overestimated approximations, amplified over time).
  - *Solution*: Decouple Q we learn from Q we act on $->$ reduce noise, "doublecheck" single bad experience $->$ more stable, faster learning
  - *Tradeoff*: DQ faster in noisy/approx environments, vanilla Q faster in simple ones
  1. Initialise $Q_1(s,a), Q_2(s,a)$
  2. Loop for each episode:
    1. do:
      1. $epsilon$-greedy $Q_1+Q_2$$->a$; break ties randomly *(combined knowledge)*
      2. Take action $a$; observe $s', r = R(s,a,s)$ *(environment reward)*
      3. With proba 0.5: (actor: $Q_1$, evaluator: $Q_2$)
        $
        Q_1(s, a) arrow.l Q_1(s, a) + alpha(r +gamma Q_2(s', op("argmax")_(a_s) Q_1(s', a_s)) - Q_1(s, a))
        $
      4. else: (actor: $Q_2$, evaluator: $Q_1$)
        $
        Q_2(s, a) arrow.l Q_2(s, a) + alpha(r +gamma Q_1(s', op("argmax")_(a_s) Q_2(s', a_s)) - Q_2(s, a))
        $
      5. $s <- s'$
    2. while $s eq.not$ terminal
  
  === Other Options
  - *Delayed Q-Learning*: Gather multiple r samples for same $(s,a)$ $->$ avg $->$ filter noise, circumvent outliers in proba. envs. $->$ + accuracy, - slower
  - *Opposition Learning*: Go against policy in early training $->$ avoid local optima through type of exploration
  - *N-step* (see A2C)
  
  == Make MC off-policy
  - *Problem:* MC is on-policy but we need to explore
  - *Solution*: Build trajs based on policy *$b$* (behaviour) but update policy *$pi$* (target)
  - *Pros*: reuse old episodes instead of simulating again, keep *$b$* fixed over episodes for NN learning

  === Importance Sampling
  - *Problem*: $b$ might take actions that $pi$ would never, hence never reaching the same state/reward $arrow$ probas are incompatible, can't update $pi$ with $b$
  - *Solution*: for each new traj. generated by *$b$*, calculate the probas of getting that traj following *$b$* and following *$pi$*: \
    $rho = (product_(k=t)^(T-1) pi(a_k | s_k) p(s_(k+1) | s_k, a_k)) / (product_(k=t)^(T-1) b(a_k | s_k) p(s_(k+1) | s_k, a_k)) = product (pi(a|s))/(b(a|s))$
    - $rho = 0$: $b$ took an action $pi$ would never take
    - $rho < 1$: $b$ took an action $pi$ is unlikely to take $arrow$ traj. is not very important
    - $rho = 1$: $b$ behaved just like $pi$ would, no update to $pi$ needed
    - $rho > 1$: $b$ took an action $pi$ is even more likely to take $arrow$ traj. is very important
    _Note: the division cancels out probas due to the env, leaving only the pure policies_

  === Off-Policy MC Control
  *Initialise:* $Q(s,a) in RR$ arbitrarily $forall s in S, a in cal(A)(s)$; $C(s,a) arrow.l 0$; $pi(s) arrow.l op("argmax")_a Q(s,a)$
  
  *Loop Forever (each episode):*
  
  1. Select behaviour policy $b$ (soft, covers all actions $pi$ might take)
  2. Generate episode using $b$: $S_0, A_0, R_1, ..., S_(T-1), A_(T-1), R_T$
  3. $G arrow.l 0$, $W arrow.l 1$
  4. *For* $t = T-1, T-2, ..., 0$: \
    1. $G arrow.l gamma G + R_(t+1)$ #h(1fr) *(Accumulate Return)*

    2. $C(S_t, A_t) arrow.l C(S_t, A_t) + W$ #h(1fr) *(Sum Weights)*
    
    3. $Q(S_t, A_t) arrow.l Q(S_t, A_t) + W/(C(S_t, A_t)) [G - Q(S_t, A_t)]$ #h(1fr) *(Update value)*
    
    4. $pi(S_t) arrow.l op("argmax")_a Q(S_t, a)$ #h(1fr) *(Improve Policy)*
    
    5. *If* $A_t eq.not pi(S_t)$ *then break*
    
    6. $W arrow.l W dot 1/(b(A_t|S_t))$
]

= Neural Networks
#container[
  - *Scalability*: Handling high-dimensional state-action spaces
  - *Function Approx*: NN replace tables to approx. Value ($Q$)/Policy ($pi$)
  
  == Policy Optimisation (REINFORCE) (On-Policy)
  - *Architecture*: Input = State (_velocity, position_); Output P(Actions) _"left"_
  - *Learning*: Update $theta$ with gradient ascent $->$ max. expected return $G$ using supervised learning. Labels = return
  - *Importance Sampling*: On-Policy $->$ reuse old episodes ("Off-Policy") $->$ more efficient: $P(pi_("new")) -> "Forward Pass"$ ; $P(pi_("old")) -> "memory"$
  - *Actor-Critic: Advantage $hat(A)$*: reduce high variance of raw returns:$ L^("IS")(theta_("old")) = hat(bb(E))_t [
  frac(pi_theta (a_t | s_t), pi_(theta_("old"))(a_t | s_t))  hat(A)_t]$
  === TRPO (Trust Region Policy Optimization) 
  - *Trust Region*: Boundary/Constraint on difference $pi_("old")->pi_("new")$ \ $delta = op("KL Divergence")$ $->$ ensure improvement without overstepping  
  - *Pros*: Stability, prevent 1 update ruin policy/performance collapse
  - *Cons*: Efficiency: KL Divergence complex/computational inefficient
  + Initialise $theta$ arbitrarily
  + *for* iteration = 1, 2, .... do:
    + Run policy $pi( a|s, theta)$ _(fixed number of steps or trajectories)_
    + Estimate Advantage $(hat(A)_t)$ for all timesteps
    + Update parameters $theta$: Maximise
       $ hat(bb(E))_t [ frac(pi_theta (a_t | s_t), pi_(theta_"old") (a_t | s_t)) hat(A)_t ] "Subject to:" hat(bb(E))_t [ K L [pi_(theta_"old") (dot | s_t), pi_theta (dot | s_t)] ] <= delta $
       
  === PPO (Proximal Policy Optimization)
  - *Concept*: Replace complex "trust region" with clipping function in Loss
  - *How?*: Compare $pi_("new") / pi_("old")$: ratio of change too high $->$ clip excess $hat(A)$
#image("PPO_Algorithm.png")
*Stability*: PPO is robust/easy to tune (via clipped objective limiting drastic updates), while DQN suffers from instability (non-i.i.d. data, moving targets) requiring careful tuning of Replay Buffers and Target Networks
  == Deep Q-Learning (Off-Policy)
  - *Architecture*: Input = State (_velocity,..., *pixels*_); Output: $Q(s,a)$ all actions
  - *Loss Function*: Reward Prediction Error (MSE): $
  "Loss" = (y - Q(s, a; theta))^2
   -> "Target" (y): r + gamma max_(a') Q(s', a'; theta^-)$
  - *Experience Replay*: Buffer($overbrace(s, "input"), overbrace(a, "output"), overbrace(r, "label"),s'...$) to solve seq. dependent data $->$ sample random *mini-batches* breaking temp. correlation $->$ more stable *supervised learning* $->$ 
  - *Label* = Target $y$ constructed via Bellman Equation
  - *Loss*: Reward prediction error
  - *Target Network $hat(Q)$*: (like Double-Q) $->$ keep target fixed for $C$ steps $->$ copy $theta$ from main $Q$ $->$ *("Stabiliser" reducing non-stationarity/freq. Q-updates)*
  - *Discount Factor*: $gamma$ balances immediate vs. future rewards (0 = short-sighted, 1 = far-sighted)
  
  // + Init: Buffer $B$ of size $N$, $Q_("main") = theta, Q_("target") = theta^- = theta$
  // + Loop episodes:
  //   // + Init. sequence $s_1 = {x_1}$ and preprocess $Phi={s_1}$* #h(1fr) (Prepare data>NN)*
  //   + Loop steps $t=1...T$
  //    + $epsilon$-greedy $->$ rand. $a$
  //    + otherwise $a_t = op("argmax")Q(s_t,a;theta)$ #h(1fr) *(Forward Pass)*
  //    + execute $a -> r$ and image $x_(t+1)$ #h(1fr) *(Observe env)*
  //    + Store transition in Buffer $B = (s_t,a_t,r_t,s_(t+1))$ #h(1fr) *(Save to memory)*
  //    + Sample random minibatch of transitions $(s_j,a_j,r_j,s_(j+1))$
  //    + Terminated? $-> y_j = r_j$, else $y_j=r_j op("max")_(a')gamma hat(Q)(Phi_(j+1),a';theta^-)$ *(target y)*
  //    + $theta <-$ Gradient Descent step on $(y - Q(s, a; theta))^2$ *(Supervised Learning)*
  //    + Every $C$ steps $hat(Q)=Q$ #h(1fr) ($theta^-=theta)$ *(copy from params to stabiliser)*

  #text(size: 3.83pt)[
  + Initialise action-value network $Q(s, a; theta)$ with random weights $theta$.
  + Initialise target network $hat(Q)(s, a; theta^-)$ with weights $theta^- = theta$.
  + Initialise replay buffer $B$ with capacity $N$.
  + Pre-populate Buffer: Run a random policy for $k$ steps, storing each transition $(s, a, r, s')$ in $B$ until it has sufficient data for sampling.
  + Loop for each episode:
    + Initialise state $s$.
    + Loop for each time step $t$:
      + Select action $a$:
        - With probability $epsilon$, select a random action.
        - Otherwise, select $a = op("argmax")_a Q(s, a; theta)$.
      + Execute action $a$, observe reward $r$ and next state $s'$.
      + Store transition $(s, a, r, s')$ in buffer $B$.
        - Note: If $B$ is full, discard the oldest transition.
      + *Sample Minibatch:* Select a random batch of transitions $(s_j, a_j, r_j, s'_j)$ from $B$.
        - *Clarification:* We sample *random transitions*, not full trajectories, to break temporal correlations.
      + *Calculate Targets* $y_j$ for the batch:
        - If $s'_j$ is terminal: $y_j = r_j$.
        - Otherwise: $y_j = r_j + gamma max_(a') hat(Q)(s'_j, a'; theta^-)$.
      + *Update $Q$:* Perform a gradient descent step on the loss $(y_j - Q(s_j, a_j; theta))^2$ with respect to parameters $theta$.
      + *Update Target Network:* Every $C$ steps, set $theta^- arrow.l theta$.
      + $s arrow.l s'$.
    ]
  
  - *Maximization Bias*: NNs worsen overestimation (noise + max operator); Double DQN fixes this by decoupling action selection (using Main Net) from value evaluation (using Target Net)
   
]

= MLOps
#container[
  == Problem definition 
  Is RL the right solution? Sequential decision making, future outcomes important, agent+env

  == Environment & MDP definition
  - Use simulation to avoid risks of real world training and to parallelise training
  - Inject noise into simulation to avoid "perfect" env
  
  === State engineering
  - reduce dimensions using PCA (Principal Component Analysis), ICA (Independent Component Analysis), auto-encoder. 
  - define terminal states
  - discretise continuous states
    
  === Action engineering
  - Choose type (binary, discrete, continuous)
  - Decide if simultaneous actions allowed _(e.g. up+rotate)_
  - Smoothen behaviour
    - frame-skipping to simulate huma reaction time, 
    - action rate limiting to avoid many fast different actions (temporal discretisation)
      
  === Reward-engineering (critical)
  - Avoid plateau (no reward for many states, and massive for some) _e.g.: use distance based rewards (more and more points closer to treasure)_
  - Compound rewards (reward multiple unrelated aspects) \ _e.g. safety, comfort, distance to destination_
  - *RHLF*: use human feedback to train reward function in supervised way. Must be constrained so tuned model doesn't drift too far.

  === Policies
  On- or off-policy? Actor-critic?
  
  == Modelling + impl.
  - Choose algo:
    1. Simplify the problem and try the algo
    2. Do hyperparam search
    3. Visualise and interpret plots
    4. Increase problem complexity
  - Choose impl. framework
    1. Check community size and activity _e.g. OpenAI Gym abandoned and forked into Gymnasium_
    2. Check if research or application oriented (ready for deployment)
    3. Check level of abstraction (do i need to re-implement stuff myself)
    4. Check dependencies
  - Design scaling (distributed implementation)
    1. Can env be sampled (_e.g. Lunar Lander_)
    2. Synchronisation mechanism
    3. Separate actor (generate experience), learner (find policy), parameters (allows scaling with multiple parallel configs). Shared replay buffer.

  == Eval + deployment
  - Policy evaluation (how well the agent policy solves the problem). Metrics: sum of rewards, average rewards, stat. comparison of policies
  - Learning evaluation (how fast did we learn the policy?). Metrics: speed of convergence, total regret
  - Hyperparam sensitivity
]

= Trustworthy AI
#container[
  - *Warning calls*: 2016 ProPublica report on discriminatory recidivism, 2018 Google Project Maven protests, 2019 OpenAI release of unsafe models
  - *AI Act*
    1. *Agency & Oversight*: Humans must oversee AI decisions
      - Human-in-the-loop (reviews every decision, e.g., doctors)
      - Human-on-the-loop (supervises overall)
      - Human-out-of-the-loop (fully autonomous, high-risk)
    2. *Technical Robustness & Safety*: Systems should not break or be easily fooled. _trick Tesla into seeing stop sign as 100MPH speed_
    3. *Privacy and Data Governance*: Protecting sensitive user data (GDPR).
    4. *Transparency*: Explaining why a decision was made, transparency
    5. *Diversity, Non-Discrimination & Fairness*: Avoiding bias.
    6. *Societal & Environmental Well-being*: Sustainability.
    7. *Accountability*: Defining who is responsible when things go wrong.
  - *Assessment*: IEEE, ISO, certificates, EASA
  - *Compliance*: processes, docu, criteria, metrics, algos
  
  == RL Specific
  - *Learning Problem*: Unlike static SW, deployed RL agents can continue to learn and might behave differently after some time $->$ recertify!!
  -   $->$ *Freezing Solution*: *Freeze* after certification until deployment
  - *Reward Engineering*: Abstract ethical concepts (like fairness/bias) must be translated into math. metrics in the Reward Function $->$ force agent to optimize for trustworthiness alongside primary goal
]

#image("Algorithms.png")