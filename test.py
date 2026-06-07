from collections import Counter
import numpy as np

from environment.state_encodings import EncodingNum
from utils import _make_encoder, make_env_from_state


def evaluate_continuous(
    q_table: np.ndarray,
    encoding: EncodingNum,
    N: int,
    test_states: list[dict],
    max_steps: int = 300
) -> dict:
    """
    Run complete games until death or board completion.
    Returns all raw statistics needed for plots.
    """
    _, obs_to_index = _make_encoder(encoding, N)

    apples_per_game = []
    steps_per_game  = []
    death_causes    = Counter()

    for state in test_states:
        env = make_env_from_state(state, encoding, N)
        obs, info = env.reset()

        terminated = truncated = False
        steps = 0

        while not (terminated or truncated):
            s = obs_to_index(obs)
            action = int(np.argmax(q_table[s]))
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if steps >= max_steps:
                break

        apples_per_game.append(info["score"])
        steps_per_game.append(steps)
        death_causes[info["death_cause"]] += 1
        env.close()

    n = len(test_states)

    return {
        "avg_apples":      np.mean(apples_per_game),
        "std_apples":      np.std(apples_per_game),
        "max_apples":      np.max(apples_per_game),
        "avg_steps":       np.mean(steps_per_game),
        "completion_rate": death_causes["completed"] / n,
        # raw data for plots
        "apples_per_game":  apples_per_game,
        "steps_per_game":   steps_per_game,
        "death_causes": {
            "wall":      death_causes.get("wall", 0),
            "self":      death_causes.get("self", 0),
            "completed": death_causes.get("completed", 0),
        },
    }


def evaluate_episodic(
    q_table: np.ndarray,
    encoding: EncodingNum,
    N: int,
    test_states: list[dict],
    max_steps: int = 300
) -> dict:
    """
    One-apple diagnostic evaluation.
    Success = reaches apple before dying.
    """
    _, obs_to_index = _make_encoder(encoding, N)

    successes       = 0
    successful_steps = []
    failed_steps    = []
    failed_causes   = []

    for state in test_states:
        env = make_env_from_state(state, encoding, N)
        obs, info = env.reset()

        terminated = truncated = False
        steps = 0
        initial_score = info["score"]
        ate_apple = False

        while not (terminated or truncated):
            s = obs_to_index(obs)
            action = int(np.argmax(q_table[s]))
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1

            if steps >= max_steps:
                break

            if info["score"] > initial_score:
                ate_apple = True
                break

        if ate_apple:
            successes += 1
            successful_steps.append(steps)
        else:
            failed_steps.append(steps)
            failed_causes.append(info.get("death_cause", "unknown"))

        env.close()

    n = len(test_states)

    return {
        "success_rate":       successes / n,
        "avg_steps_success":  np.mean(successful_steps) if successful_steps else np.nan,
        "avg_steps_failure":  np.mean(failed_steps)     if failed_steps     else np.nan,
        # raw distributions
        "successful_steps":   successful_steps,
        "failed_steps":       failed_steps,
        "failed_causes":      dict(Counter(failed_causes)),
    }
