# Start Point
Although the title of the project suggests building the model "from scratch," much of the implementation is heavily influenced by (and, in some cases, directly inspired by) the work done in repositories like [Zeta36’s chess-alpha-zero](https://github.com/Zeta36/chess-alpha-zero/) and [NeymarL’s ChineseChess-AlphaZero](https://github.com/NeymarL/ChineseChess-AlphaZero). Specifically, the project benefits greatly from the board environment for Chinese Chess that these repositories provide. The primary goal of this endeavor is to replicate the success of AlphaZero, the groundbreaking system from 2017, in the context of Chinese Chess. Although several years have passed since AlphaZero’s debut, recent advances in large language models (LLMs)—especially in areas like instruction finetuning and reasoning-based reinforcement learning (RL)—have reignited interest in RL’s potential for generative intelligence. 

I’m aiming to explore RL more deeply, not merely to replicate AlphaZero, but to gain a better understanding of the underlying principles and the unique factors that led to its success. **A key difference in my approach is a focus on closely monitoring and comparing the performance differences across various setups, which will allow me to dissect the core elements responsible for the "magic" of AlphaZero and potentially gain fresh insights into the state-of-the-art advancements in RL.**

This version expands on the motivation behind the project while also highlighting the importance of tracking setup differences and understanding the factors that contribute to the success of AlphaZero.

# Understanding MCTS Cold Start in AlphaGo Zero

Monte Carlo Tree Search (MCTS) plays a crucial role in the self-play reinforcement learning pipeline of AlphaGo Zero (AGZ) and its successors. One of the biggest mysteries surrounding AGZ is how MCTS functions when starting with a completely random policy and value model. Unlike traditional game trees, where moves are chosen based on the adversary’s best response, MCTS selects moves based on an expectation over possible adversary moves. This distinction is particularly interesting during the cold start phase, where the system begins without any prior knowledge about optimal play: how it gradually converge to a expert policy. 

## Why Start with MCTS in a Random Policy Setting?

At the outset, the model has no strategic understanding of the game beyond its fundamental rules. With a completely untrained policy and value function, MCTS helps establish an initial exploration mechanism that allows the system to accumulate meaningful data. Even though the rollouts are based on a random policy, the search tree introduces a structured way of selecting moves by prioritizing more promising actions based on visit counts and exploration-exploitation trade-offs.

## Experimental Analysis

To better understand MCTS behavior during cold start, we conducted several experiments:

### 1. Impact of Single vs. Multi-threading on Rollouts
MCTS relies on simulations to explore the game tree, and the number of simulations can significantly impact the quality of decision-making. We analyze how single-threaded versus multi-threaded execution affects:
- The number of states explored per move.
- The depth reached in the game tree.
- Convergence speed of the policy.

### 2. Effect of Exploration Parameters on Rollouts
The exploration parameter `C_{puct}` in AGZ (referred to as `wgt_p` in `config.py`) controls how much weight is given to exploration versus exploitation. We conduct experiments to observe how different values of this parameter influence:
- The diversity of moves considered.
- The stability of the policy over training iterations.
- The quality of rollouts during early training.

### 3. Comparing MCTS Behavior in Opening and Endgame Phases
The complexity of move selection differs between the opening and endgame phases. We investigate:
- How MCTS performs in an open, high-branching early-game state versus a more constrained endgame.
- Differences in move diversity and rollout depth between these phases.
- Whether MCTS struggles more in one phase compared to the other when starting from a random model.


To examine these questions, the following experiments are conducted. (no_zero means a state's visiting count is not zero, while ge_10 means visiting count greater or equal to 10) 

[Colab Exps to Answer the above questions](https://colab.research.google.com/drive/1PCWqLtl3ZDfq_4fv4Ck5uRowS0eNzWv2#scrollTo=E37QMPY-LLC8)

For the questions listed above, from what we see in the experiments, we can conclude

- multi-threading will reach more states with similar visit count and shallower tree depth. compare exp2 and exp4, we can see 
```
# exp 2
State distribution in MCTS tree: 506,
no_zero: 307
ge_10: 235
Average depth: 29.642
# exp 4
State distribution in MCTS tree: 550,
no_zero: 332
ge_10: 233
Average depth: 16.2835
```
- Greater Cpuct results in more states with more visit count(greater non-zero states and ge_10 states). 
```
# exp 2
State distribution in MCTS tree: 506,
no_zero: 307
ge_10: 235
Average depth: 29.642
# exp 3
State distribution in MCTS tree: 647,
no_zero: 393
ge_10: 354
Average depth: 41.997
```
- opening board will lead to broader states visited and shallower depth
```
# exp4
State distribution in MCTS tree: 550,
no_zero: 332
ge_10: 233
Average depth: 16.2835
# exp7
State distribution in MCTS tree: 1994,
no_zero: 511
ge_10: 32
Average depth: 2.392
```

# MCTS Cold Starting: is Random Truly Uniformly Random?
Implement MCTS based on a random policy is extremely important for correctness. The alphazero algo is not complex but there are plenty of obstacles for correctness, like in the above section, slight modification can result in huge difference. To further verify the correctness of self-play + mcts code, we can conduct such a thought experiment: If the random policy, mcts and self-play are correctly implemented, from a fair opening, red side and black side will end up with equal winning ratio. Based on this assumption, test_self_play.py are called for hundreds of times, it self-play until game end. To my surprise, the game policy is not fair, black wins 5 out of 8 games, if not more. This strange behavior puzzles me days and I try to verify every suspicious aspects: whether the fairness is mutual(if game starts with black, will red wins more), whether state hashing has problems(because I will flip the state for black to pretend as it is red)... But unfortunately the results stay the same black wins most of the time.
About what the problem is, I won't go too deep into the debug process, But give the final findings: **legal_moves order matters** Here is why
```
    def mcts_srch_once(self, board, level=0):
        """
        Evaluate as if it's red, Store statistics as if it's red, But move as what it really is.
        """
        player = board.turn
        state = board.FENboard() if player is RED else board.fliped_FENboard()
        vl = self._config.virtual_loss
        with self._locks[state]:
            # Expland and Eval if leaf node
            if state not in self._tree:
                stats = self._tree[state]
                # if it is end
                if stats.v is None:
                    ps, v = self.evaluate(board, level)
                    p_all = 0
                    legal_mvs = []
                    if ps is not None:
                        with self._print_lock:
                            logger.info(f"{board.turn} {level} {ChessBoard.hash_fen_code(state)} {len(board.legal_moves())}")
                        for m in random.sample(board.legal_moves(), len(board.legal_moves())):
                            m = ChessBoard.flip_move(m) if board.turn == BLACK else m
                            p_all += ps[action_labels[m]]
                            legal_mvs.append(action_labels[m])
```
 random.sample(board.legal_moves(), len(board.legal_moves())) is a revised piece, before it is  board.legal_moves() only. This iteration will cause action states (_as in the repo) to be stored in the dictionary in the same order as it is in board.legal_moves(). Then in action_selection, the following logic will check the actions in that order. And "random.random() < 0.5" is where problems emerge: suppose all move are of same v, and a good move is first iterated, then is will only have 0.5^N chances to stay best although it is a good move. But isn't legal_moves() random? no, it isn't. It may put attack pieces first and they will be wiped from best_moves if no prior knowledge presented.
```
        for i, (move, stat) in enumerate(ss._as.items()):
            p = stat.p if not is_root else (1 - e) * stat.p + e * noise[i]
            v = stat.q + w_p * p * sqrt_num / (1 + stat.n)
            # NOTE: if the good move is in the front of the list, it will be very probable to be replaced 
            if v == best_v:
                if random.random() < 0.5:
                    best_v = v
                    best_move = move
            elif v > best_v:
                best_v = v
                best_move = move
```
After revising board.legal_moves() to a shuffled version random.sample(board.legal_moves(), len(board.legal_moves())), the winning ratio is close to 0.5 for both sides.
Note the above problem is only related to my implementation, but the idea of how to verify the correctness of self-play and MCTS should be similar for other implementations.

# Model
This might be the simplest part of the whole thing, nothing special to be shared here, the code explain itself. Let's move on to the system part.

# System: Design and Implementations
As I begin this small project, several design decisions need to be made based on the current system setup. One of my desktop machines features an Intel(R) Core(TM) i9-10940X CPU @ 3.30GHz with 28 processors, paired with an NVIDIA RTX 3090 GPU. The system design is aimed at fully utilizing this hardware configuration. Let's examine the expected scenarios:

- MCST is likely slow and might be more CPU-dependent due to the sequential nature of tree search.
- MCST might require parallelism and game-playing requires parallelism too.
- Model predictions, when batched efficiently, should run quickly on the GPU.
The system should be capable of loading multiple models to facilitate playing a game between two models.
It’s preferable to separate the model server and client into distinct processes for better system decoupling, leading to easier maintenance and scalability. Through collaboration with Claude and GPT, a ZMQ-based solution has been developed. The design can be fully explained by the code, and here is the lessons learnt
## Blocking a thread might cause client and server deadlock each other
At first, the code here is not with timeout set [Where It Could Deadlock Client](https://github.com/revv00/first_move/blob/ac510b66a547bfe48566e24cdca18896b08a75b3/src/first_move/model/server.py#L78), when queue is empty, the server thread will block here and as no predition results are received the clients won't send new messages.
## Sharing Sockets in Threads Causes Corruption
In the serving code, receiving thread and sending thread are separated to better utilize gpu, but zmq's socket is not designed to be shared.  And the consequence is that it will corrupt the memory. It took a lot of time to debug this memory corruption issue, and the final solution is to build a PAIRed socket between sender and receiver and let receiver to finally send back the predictions.

