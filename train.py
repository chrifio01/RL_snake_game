import random
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from agent.tabular_agent import TabularQAgent
from environment.reward_functions import get_reward, Event
from environment.snake_world import EncodingNum
from utils import make_env_from_state

# for determinism
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)



@dataclass
class TrainLog:
    encoding: str
    seed: int

    # Per-episode (length == n_episodes)
    success:       list[bool]  = field(default_factory=list)
    ep_length:     list[int]   = field(default_factory=list)
    apples:        list[int]   = field(default_factory=list)
    epsilon_curve: list[float] = field(default_factory=list)

    # Logged every LOG_EVERY episodes
    rolling_success:   list[float] = field(default_factory=list)
    rolling_length:    list[float] = field(default_factory=list)
    wall_clock_per_1k: list[float] = field(default_factory=list)
    log_episodes:      list[int]   = field(default_factory=list)

    # Unique-state coverage at every 10 % of training
    unique_states_curve:    list[int] = field(default_factory=list)
    unique_states_episodes: list[int] = field(default_factory=list)


@dataclass
class EvalStats:
    encoding:                  str
    n_episodes:                int
    mean_return:               float
    std_return:                float
    mean_apples:               float
    std_apples:                float
    max_apples:                int
    mean_ep_length:            float
    success_rate:              float
    mean_steps_to_first_apple: float   # NaN when no episode succeeded

    def print(self):
        print(f"\n  Eval [{self.encoding}]  ({self.n_episodes} episodes, greedy policy)")
        print(f"    {'mean_return':<28} {self.mean_return:+.3f}  ±{self.std_return:.3f}")
        print(f"    {'mean_apples':<28} {self.mean_apples:.3f}  ±{self.std_apples:.3f}")
        print(f"    {'max_apples':<28} {self.max_apples}")
        print(f"    {'mean_ep_length':<28} {self.mean_ep_length:.1f}")
        print(f"    {'success_rate':<28} {self.success_rate:.1%}")
        print(f"    {'mean_steps_to_first_apple':<28} {self.mean_steps_to_first_apple:.1f}")

def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train(
        agent:          TabularQAgent,
        obs_to_index,
        encoding:       EncodingNum,
        episode_states: list[dict],
        N:              int,
        seed:           int,
        log_every:      int,
        max_steps:      int,
) -> TrainLog:
    # init
    n_episodes = len(episode_states)
    label      = encoding.name
    log        = TrainLog(encoding=label, seed=seed)

    visited_states = set()
    checkpoint_eps = {
        int(n_episodes * pct): pct
        for pct in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    }

    success_window = deque(maxlen=log_every)
    length_window  = deque(maxlen=log_every)
    window_start   = time.perf_counter()

    _set_seed(seed)

    print(f"\n{'=' * 60}")
    print(f"  Training {label}  |  {n_episodes:,} episodes  |  encoding={encoding} | seed={seed}")
    print(f"{'=' * 60}")

    for ep in range(1, n_episodes + 1):
        state  = episode_states[ep - 1]
        env    = make_env_from_state(state, encoding, N)
        obs, _ = env.reset(seed=seed, options=state)
        s      = obs_to_index(obs)

        total_r          = 0.0
        ep_apples        = 0
        steps            = 0
        first_apple_step = None

        for step in range(max_steps):
            a                           = agent.select_action(s)
            obs_next, r, term, trunc, _ = env.step(a)
            done                        = term or trunc
            s_next                      = obs_to_index(obs_next)

            agent.update(s, a, r, s_next, done)
            visited_states.add(s)

            total_r += r
            steps   += 1

            if r == get_reward(Event.apple_taken):
                ep_apples += 1
                if first_apple_step is None:
                    first_apple_step = step + 1

            s = s_next
            if done:
                break

        env.close()
        agent.decay_epsilon()

        ep_success = ep_apples >= 1
        log.success.append(ep_success)
        log.ep_length.append(steps)
        log.apples.append(ep_apples)
        log.epsilon_curve.append(agent.epsilon)

        success_window.append(float(ep_success))
        length_window.append(float(steps))

        if ep % log_every == 0:
            now          = time.perf_counter()
            per_1k       = (now - window_start) / log_every * 1000
            window_start = now

            roll_success = float(np.mean(success_window))
            roll_length  = float(np.mean(length_window))

            log.rolling_success.append(roll_success)
            log.rolling_length.append(roll_length)
            log.wall_clock_per_1k.append(per_1k)
            log.log_episodes.append(ep)

            print(
                f"  [{label}] ep {ep:>7,} | "
                f"success {roll_success:.1%} | "
                f"length {roll_length:5.1f} | "
                f"eps {agent.epsilon:.3f} | "
                f"{per_1k:.2f}s/1k"
            )

        if ep in checkpoint_eps:
            log.unique_states_curve.append(len(visited_states))
            log.unique_states_episodes.append(ep)
            print(
                f"  [{label}] {checkpoint_eps[ep]:.0%} done — "
                f"unique states visited: {len(visited_states):,}"
            )

    return log


def evaluate(
        agent,
        obs_to_index,
        encoding,
        N,
        eval_states,
        max_steps
):
    label                = encoding.name
    returns              = []
    apples_list          = []
    lengths              = []
    successes            = []
    steps_to_first_apple = []

    for state in eval_states:
        env = make_env_from_state(state, encoding, N)
        obs, _ = env.reset(options=state)
        s                = obs_to_index(obs)
        total_r          = 0.0
        apples           = 0
        steps            = 0
        first_apple_step = None

        for step in range(max_steps):
            a                      = agent.greedy_action(s)
            obs, r, term, trunc, _ = env.step(a)
            done                   = term or trunc
            s                      = obs_to_index(obs)
            total_r                += r
            steps                  += 1

            if r == get_reward(Event.apple_taken):
                apples += 1
                if first_apple_step is None:
                    first_apple_step = step + 1

            if done:
                break

        env.close()
        returns.append(total_r)
        apples_list.append(apples)
        lengths.append(steps)
        successes.append(apples >= 1)
        if first_apple_step is not None:
            steps_to_first_apple.append(first_apple_step)

    stats = EvalStats(
        encoding=label,
        n_episodes=len(eval_states),
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        mean_apples=float(np.mean(apples_list)),
        std_apples=float(np.std(apples_list)),
        max_apples=int(np.max(apples_list)),
        mean_ep_length=float(np.mean(lengths)),
        success_rate=float(np.mean(successes)),
        mean_steps_to_first_apple=(
            float(np.mean(steps_to_first_apple))
            if steps_to_first_apple else float("nan")
        ),
    )

    stats.print()
    return stats
