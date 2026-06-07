from gymnasium.wrappers import TransformObservation
from gymnasium import spaces

from .state_encodings import EncodingNum


def make_sb3_compatible(env):
    """
    Convert observations so that all Discrete spaces start at 0.

    E1:
        danger distance: [1, N] -> [0, N-1]
        apple displacement: [-(N-1), N-1] -> [0, 2N-2]

    E2:
        apple displacement: [-(N-1), N-1] -> [0, 2N-2]

    E3:
        already SB3 compatible.
    """

    N = env._N
    encoding = env._encoding_number

    if encoding == EncodingNum.E1:

        def transform(obs):
            obs = obs.copy()

            obs["nearest_danger_right"] -= 1
            obs["nearest_danger_up"]    -= 1
            obs["nearest_danger_left"]  -= 1
            obs["nearest_danger_down"]  -= 1

            obs["apple_x"] += N - 1
            obs["apple_y"] += N - 1

            return obs

        obs_space = spaces.Dict({
            "nearest_danger_right": spaces.Discrete(N),
            "nearest_danger_up":    spaces.Discrete(N),
            "nearest_danger_left":  spaces.Discrete(N),
            "nearest_danger_down":  spaces.Discrete(N),

            "apple_x": spaces.Discrete(2 * N - 1),
            "apple_y": spaces.Discrete(2 * N - 1),

            "direction": spaces.Discrete(4),
        })

        return TransformObservation(
            env,
            transform,
            observation_space=obs_space
        )

    elif encoding == EncodingNum.E2:

        def transform(obs):
            obs = obs.copy()

            obs["apple_x"] += N - 1
            obs["apple_y"] += N - 1

            return obs

        obs_space = spaces.Dict({
            "nearest_danger_right": spaces.Discrete(2),
            "nearest_danger_up":    spaces.Discrete(2),
            "nearest_danger_left":  spaces.Discrete(2),
            "nearest_danger_down":  spaces.Discrete(2),

            "apple_x": spaces.Discrete(2 * N - 1),
            "apple_y": spaces.Discrete(2 * N - 1),

            "direction": spaces.Discrete(4),
        })

        return TransformObservation(
            env,
            transform,
            observation_space=obs_space
        )

    elif encoding == EncodingNum.E3:
        return env

    raise ValueError(f"Unknown encoding: {encoding}")
