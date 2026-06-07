# Autonomous and Adaptive Systems Project

## Overview

This project investigates how different state representations affect the performance of tabular Q-learning agents in the Snake game. Three state encodings are compared while keeping the environment, reward function, and training setup identical.

## Objectives

- Implement a custom Snake environment as a Markov Decision Process (MDP).
- Train tabular Q-learning agents with different state representations.
- Evaluate the impact of state encoding on learning efficiency and performance.
- Analyze agent behavior and limitations of tabular reinforcement learning.

## State Encodings

### E1 – Distance-Based Encoding
- Distance to the nearest obstacle in four directions.
- Relative position of the apple.
- Current snake heading.

### E2 – Boolean Danger Encoding
- Immediate danger flags in four directions.
- Relative position of the apple.
- Current snake heading.

### E3 – Hybrid Encoding
- Immediate danger flags in four directions.
- Absolute coordinates of the snake head.
- Absolute coordinates of the apple.

## Environment

- Grid size: 7 × 7
- Actions: Up, Down, Left, Right
- Reward:
  - +1 for eating an apple
  - -1 for collision
  - -0.01 per step
- Training episodes: 500,000

## Results

| Encoding | Mean Apples | Max Apples |
|-----------|------------|------------|
| E1 | 5.03 | 24 |
| E2 | 3.65 | 19 |
| E3 | 4.88 | 24 |

### Main Findings

- E1 achieved the best overall performance.
- E2 showed the lowest performance due to limited obstacle awareness.
- E3 performed nearly as well as E1 despite using raw coordinates.
- None of the agents completed the entire grid.

## Conclusion

The study demonstrates that state representation has a significant impact on reinforcement learning performance. Richer encodings improve navigation and long-term survival, while simpler representations limit the agent's ability to plan ahead.

## Authors

Christian Joseph Fiore

University of Bologna  
Master's degree in Artificial Intelligence

Autonomous and Adaptive Systems
