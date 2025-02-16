# Start Point
Although the title of the project suggests building the model "from scratch," much of the implementation is heavily influenced by (and, in some cases, directly inspired by) the work done in repositories like [Zeta36’s chess-alpha-zero](https://github.com/Zeta36/chess-alpha-zero/) and [NeymarL’s ChineseChess-AlphaZero](https://github.com/NeymarL/ChineseChess-AlphaZero). Specifically, the project benefits greatly from the board environment for Chinese Chess that these repositories provide. The primary goal of this endeavor is to replicate the success of AlphaZero, the groundbreaking system from 2017, in the context of Chinese Chess. Although several years have passed since AlphaZero’s debut, recent advances in large language models (LLMs)—especially in areas like instruction finetuning and reasoning-based reinforcement learning (RL)—have reignited interest in RL’s potential for generative intelligence. 

I’m aiming to explore RL more deeply, not merely to replicate AlphaZero, but to gain a better understanding of the underlying principles and the unique factors that led to its success. **A key difference in my approach is a focus on closely monitoring and comparing the performance differences across various setups, which will allow me to dissect the core elements responsible for the "magic" of AlphaZero and potentially gain fresh insights into the state-of-the-art advancements in RL.**

This version expands on the motivation behind the project while also highlighting the importance of tracking setup differences and understanding the factors that contribute to the success of AlphaZero.

# MCTS when Cold Starting

