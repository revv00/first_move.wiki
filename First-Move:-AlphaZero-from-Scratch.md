# Start Point
Although the title of the project suggests building the model "from scratch," much of the implementation is heavily influenced by (and, in some cases, directly inspired by) the work done in repositories like [Zeta36’s chess-alpha-zero](https://github.com/Zeta36/chess-alpha-zero/) and [NeymarL’s ChineseChess-AlphaZero](https://github.com/NeymarL/ChineseChess-AlphaZero). Specifically, the project benefits greatly from the board environment for Chinese Chess that these repositories provide. The primary goal of this endeavor is to replicate the success of AlphaZero, the groundbreaking system from 2017, in the context of Chinese Chess. Although several years have passed since AlphaZero’s debut, recent advances in large language models (LLMs)—especially in areas like instruction finetuning and reasoning-based reinforcement learning (RL)—have reignited interest in RL’s potential for generative intelligence. 

I’m aiming to explore RL more deeply, not merely to replicate AlphaZero, but to gain a better understanding of the underlying principles and the unique factors that led to its success. **A key difference in my approach is a focus on closely monitoring and comparing the performance differences across various setups, which will allow me to dissect the core elements responsible for the "magic" of AlphaZero and potentially gain fresh insights into the state-of-the-art advancements in RL.**

This version expands on the motivation behind the project while also highlighting the importance of tracking setup differences and understanding the factors that contribute to the success of AlphaZero.

# MCTS when Cold Starting for Random Model
During the cold start phase, the system begins with only a foundational understanding of the environment—in this case, the chessboard and its fundamental structure. However, no prior knowledge about gameplay, strategies, or optimal move sequences is injected into the model.
Here we do some experiments to show(I'll explain every experiment later on),
- How single/multi threading affects rollingout (states explored and depth that can be reached)
- How exploring parameters(Cpuct in the paper wgt_p in config.py) affect rollingout 
- What it looks like when in opening game and in endgame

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
