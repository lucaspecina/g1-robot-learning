"""PPO tal como se arma a mano en L9.2, para que L9.3 lo use sin reescribirlo.

Es el carrito con el palo de Gymnasium (CartPole-v1): 4 números de estado, 2
acciones (empujar a la izquierda o a la derecha), +1 por cada paso que el palo
sigue arriba. Varias copias del entorno juntan intentos a la vez; el actor y el
crítico son dos redes chicas.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from torch import nn


def small_net(outputs: int) -> nn.Module:
    return nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


def advantages(rewards, values, ended, last_value, gamma: float, lam: float):
    """Ventaja de cada paso con GAE. Con lam = 1 es retorno desde ese paso menos V(s).

    Todo con forma (pasos, entornos); `ended` vale 1 donde el episodio terminó en ese paso.
    """
    steps = len(rewards)
    advantage = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(steps)):
        next_value = last_value if t == steps - 1 else values[t + 1]
        surprise = rewards[t] + gamma * next_value * (1 - ended[t]) - values[t]
        running = surprise + gamma * lam * (1 - ended[t]) * running
        advantage[t] = running
    return advantage


def train(total_steps: int = 200_000, n_envs: int = 8, steps_per_env: int = 128, gamma: float = 0.99,
          lam: float = 0.95, clip: float = 0.2, entropy_coef: float = 0.01, epochs: int = 4,
          minibatch: int = 256, lr: float = 1e-3, anneal: bool = True, seed: int = 0):
    """Entrena PPO y devuelve (actor, curva). La curva tiene (pasos juntados, retorno medio de los últimos 20 episodios)."""
    torch.manual_seed(seed)
    envs = [gym.make("CartPole-v1") for _ in range(n_envs)]
    obs = np.stack([env.reset(seed=seed * 100 + i)[0] for i, env in enumerate(envs)])
    actor, critic = small_net(2), small_net(1)
    params = [*actor.parameters(), *critic.parameters()]
    optimizer = torch.optim.Adam(params, lr=lr, eps=1e-5)
    episode_return, finished, curve, steps = np.zeros(n_envs), [], [], 0
    while steps < total_steps:
        if anneal:  # la tasa de aprendizaje baja en línea recta hasta 0 al final
            for group in optimizer.param_groups:
                group["lr"] = lr * (1 - steps / total_steps)
        states, actions, log_probs, rewards, ended, values = [], [], [], [], [], []
        for t in range(steps_per_env):
            state = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                policy = torch.distributions.Categorical(logits=actor(state))
                action = policy.sample()
                value = critic(state)[:, 0]
            next_obs, reward, done = [], [], []
            for i, env in enumerate(envs):
                o, r, terminated, truncated, _ = env.step(int(action[i]))
                episode_return[i] += r
                if terminated or truncated:
                    finished.append(episode_return[i])
                    episode_return[i] = 0
                    o, _ = env.reset()
                next_obs.append(o)
                reward.append(r)
                done.append(float(terminated))  # cortar por tiempo no es "caerse": se sigue contando el futuro
            states.append(state)
            actions.append(action)
            log_probs.append(policy.log_prob(action))
            values.append(value)
            rewards.append(torch.tensor(reward, dtype=torch.float32))
            ended.append(torch.tensor(done))
            obs = np.stack(next_obs)
        with torch.no_grad():
            last_value = critic(torch.tensor(obs, dtype=torch.float32))[:, 0]
        values_t = torch.stack(values)
        advantage = advantages(torch.stack(rewards), values_t, torch.stack(ended), last_value, gamma, lam)
        target = (advantage + values_t).flatten()
        S, A, LP, ADV = torch.cat(states), torch.cat(actions), torch.cat(log_probs), advantage.flatten()
        for _ in range(epochs):
            order = torch.randperm(len(S))
            for start in range(0, len(S), minibatch):
                idx = order[start:start + minibatch]
                policy = torch.distributions.Categorical(logits=actor(S[idx]))
                ratio = (policy.log_prob(A[idx]) - LP[idx]).exp()
                adv = (ADV[idx] - ADV[idx].mean()) / (ADV[idx].std() + 1e-8)
                actor_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                critic_loss = ((critic(S[idx])[:, 0] - target[idx]) ** 2).mean()
                loss = actor_loss + 0.5 * critic_loss - entropy_coef * policy.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
        steps += n_envs * steps_per_env
        curve.append((steps, float(np.mean(finished[-20:])) if finished else 0.0))
    return actor, curve
