import torch

from toolkit.rl import ppo


def test_with_lambda_one_the_advantage_is_return_to_go_minus_value():
    rewards = torch.ones(5, 1)
    values = torch.tensor([[0.5], [0.4], [0.3], [0.2], [0.1]])
    ended = torch.tensor([[0.0], [0.0], [0.0], [0.0], [1.0]])
    gamma = 0.9
    advantage = ppo.advantages(rewards, values, ended, torch.zeros(1), gamma, lam=1.0)
    return_to_go = torch.tensor([[sum(gamma**k for k in range(5 - t))] for t in range(5)])
    assert torch.allclose(advantage, return_to_go - values, atol=1e-6)


def test_a_short_training_runs_and_reports_returns():
    actor, curve = ppo.train(total_steps=2048, seed=0)
    assert len(curve) == 2
    assert actor(torch.zeros(1, 4)).shape == (1, 2)
