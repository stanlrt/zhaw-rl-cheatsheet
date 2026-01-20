Here is a comprehensive 50-question quiz covering the entire course, including specific questions mentioned in the transcript (marked with \*) and new questions covering all lectures and clinics.
Section 1: Foundations & Basic Concepts
Ref: Lectures 1 & 2, Transcript
1. :* What is the fundamental difference between a reward (r 
t
​
 ) and the return (G 
t
​
 )? Which one does the agent ultimately maximize?
2. The Agent: In the RL framework, what specific entity is responsible for taking actions?
3. Markov Property: A state is considered Markovian if the future depends only on the ________ and not the past history.
4. Value Function: Define V(s) in plain English. What does it predict?
5. Q-Function: How does Q(s,a) differ from V(s)?
6. Exploration vs. Exploitation: Why can't a greedy agent that always chooses the highest estimated reward learn the optimal policy?
7. Discount Factor: What is the role of γ (gamma) in the return calculation? What happens if γ=0?
8. Model-Based vs. Model-Free: Does Q-Learning require a model of the environment (transition probabilities) to work?
9. Policy: What is a stochastic policy π(a∣s)?
10. Terminal State: What happens to the future return when an agent reaches a terminal state?
Section 2: Value Optimization (Q-Learning & TD)
Ref: Lecture 2, 7, Transcript
11. :* (Paper Problem)
    ◦ State S 
1
​
 , Action a 
1
​
 , Reward +10, Next State S 
2
​
 .
    ◦ Current Q(S 
1
​
 ,a 
1
​
 )=0. maxQ(S 
2
​
 ,a 
′
 )=5.
    ◦ α=0.1,γ=0.9.
    ◦ Calculate the new Q(S 
1
​
 ,a 
1
​
 ).
12. :* Which of these algorithms is Off-Policy? A) SARSA B) Q-Learning. Explain why.
13. TD Error: Write the equation for the Temporal Difference error in Q-learning.
14. Update Timing: Does Monte Carlo wait for the episode to end to update parameters? Does TD learning wait?
15. Greedy Policy: If you are strictly following a greedy policy based on current Q-values, are you exploring?
16. Q-Table: In a tabular setting with 10 states and 4 actions, how many entries does the Q-table have?
17. Double Q-Learning: What specific problem (bias) does Double Q-Learning address?
18. Initialization: Why might initializing Q-values to optimistic (high) values help with exploration?
19. Convergence: True or False: Q-learning guarantees convergence to the optimal policy even if you explore randomly, provided you explore enough.
20. N-Step TD: How does N-step TD learning bridge the gap between 1-step TD and Monte Carlo?
Section 3: Policy Optimization & Actor-Critic
Ref: Lectures 4 & 5, Transcript
21. :* How is the Advantage function A(s,a) defined mathematically in terms of Q(s,a) and V(s)?
22. :* Why do we subtract a baseline (like V(s)) from the return in Policy Gradient methods?
23. The "Actor": In Actor-Critic methods, what function does the "Actor" represent?
24. The "Critic": What function does the "Critic" typically estimate?
25. :* Is the REINFORCE algorithm On-Policy or Off-Policy?
26. Policy Gradient Theorem: In simple terms, how does the policy gradient update change the probability of an action based on the return?
27. Constraint: True or False: In pure REINFORCE, you must wait until the end of the episode to update the policy.
28. Probabilities: Why do we use the log probability (∇lnπ) in the policy gradient update?
29. Sampling: Why is REINFORCE generally considered less sample-efficient than Actor-Critic?
30. Exploration in PG: How does a Policy Gradient agent explore? (Hint: It relates to the stochasticity of the output).
Section 4: Deep Reinforcement Learning
Ref: Lectures 10 & 11
31. Experience Replay: Why is an Experience Replay buffer necessary for training DQN? (Hint: i.i.d assumptions).
32. Target Networks: What instability in DQN does the "Target Network" solve?
33. DQN Output: In a Deep Q-Network for Atari, the input is the screen image. What is the output layer size equal to?
34. PPO Constraint: How does Proximal Policy Optimization (PPO) prevent the new policy from changing too much from the old policy?
35. TRPO: What does TRPO use to measure the distance between two policies? (Hint: KL Divergence).
36. Continuous Actions: Can standard DQN handle continuous action spaces easily? Why or why not?
37. Input Processing: In the robotics clinic, how was the Lidar data processed before entering the network?
38. Training Stability: Which is generally easier to tune and more stable: DQN or PPO?
39. Overestimation: Does using a neural network as a function approximator eliminate the maximization bias found in tabular Q-learning?
40. Sim-to-Real: What is "Domain Randomization" in the context of transferring Deep RL policies to real robots?
Section 5: Engineering, Ethics & Operations
Ref: Lectures 3, 9, 13, 14
41. Reward Shaping: What is the risk of "Reward Hacking" when engineering complex rewards?
42. Sparse Rewards: Why is it difficult for an agent to learn in an environment where the reward is non-zero only at the very end?
43. :* In Off-policy learning (like advanced tabular methods), what is the importance sampling ratio used for?
44. :* Define "Regret" in the context of an RL agent's performance.
45. RLHF Component: In RL from Human Feedback, we train a specific model to mimic human preferences. What is this model called?
46. Elo Rating: How is the Elo system used in training Large Language Models with RL?
47. Curriculum Learning: In the Robotics clinic, the agent learned simple tasks before complex ones. What is this technique called?
48. Safety: Can we guarantee safety in a standard RL exploration phase?
49. Deployment: What is "Drift" in the context of a deployed RL agent?
50. :* True or False: You can use an epsilon-greedy strategy in REINFORCE (Monte Carlo Policy Gradient) to explore actions while updating the policy correctly.
--------------------------------------------------------------------------------
How would you like to proceed? We can pick a section to solve, or I can provide the answer key for specific tricky questions (like the "Exam Trap" #50).