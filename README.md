# PPO-Based Inverted Pendulum Control

A PyTorch implementation of the **Proximal Policy Optimization (PPO)** algorithm for solving the continuous-control `Pendulum-v1` environment.

The project evaluates PPO with and without policy clipping and **Generalized Advantage Estimation (GAE)**. It includes Gaussian policy and value networks, trajectory collection, experience replay, policy and value-loss analysis, pendulum trajectory visualization, and a two-dimensional value-function landscape.

## Key Features

- PPO implemented using PyTorch
- Continuous-action Gaussian policy
- Feed-forward policy and value networks
- Generalized Advantage Estimation
- Clipped and unclipped PPO comparisons
- Experience replay buffer
- Learning, policy-loss, and value-loss curves
- Pendulum trajectory visualization
- Two-dimensional state-value landscape
- Custom pendulum environment
