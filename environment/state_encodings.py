"""
Different encodings of the state translated to gymnasium.spaces for the observation attribute of the Env
"""
from gymnasium import spaces
import numpy as np
from enum import Enum

class EncodingNum(Enum):
    E1 = 0
    E2 = 1
    E3 = 2

def get_observation_space(encoding_number: EncodingNum, N: int):

    danger_bool = spaces.Discrete(2)   # 0=safe, 1=danger
    danger_dist = spaces.Discrete(N, start=1)   # 1=adjacent, N=far wall
    apple_disp  = spaces.Discrete(2*N - 1, start=-(N-1))    # displacement in [-N+1, N-1]
    apple_pos   = spaces.Discrete(N)    # absolute position in [0, N-1]
    direction   = spaces.Discrete(4)    # 4 possible headings

    if encoding_number.value == 0:
        return spaces.Dict({
            "nearest_danger_right": danger_dist,
            "nearest_danger_up":    danger_dist,
            "nearest_danger_left":  danger_dist,
            "nearest_danger_down":  danger_dist,
            "apple_x":   apple_disp,
            "apple_y":   apple_disp,
            "direction": direction,
        })
    elif encoding_number.value == 1:
        return spaces.Dict({
            "nearest_danger_right": danger_bool,
            "nearest_danger_up":    danger_bool,
            "nearest_danger_left":  danger_bool,
            "nearest_danger_down":  danger_bool,
            "apple_x":   apple_disp,
            "apple_y":   apple_disp,
            "direction": direction,
        })
    elif encoding_number.value == 2:
        return spaces.Dict({
            "nearest_danger_right": danger_bool,
            "nearest_danger_up":    danger_bool,
            "nearest_danger_left":  danger_bool,
            "nearest_danger_down":  danger_bool,
            "apple_x":  apple_pos,
            "apple_y":  apple_pos,
            "snake_x":  apple_pos,  # same range as apple
            "snake_y":  apple_pos,  # same range as apple
            "direction": direction,
        })

def env_params2state(encoding_number, snake_pos, snake_dir, apple_pos, N, grid):
    snake_x, snake_y = snake_pos
    apple_x, apple_y = apple_pos

    def _is_danger(x, y):
        if x < 0 or x >= N or y < 0 or y >= N:
            return 1
        return int(grid[x, y, 1])   # int for discrete obs space

    def _dist_encoding():
        body_right = np.nonzero(grid[snake_x + 1:, snake_y, 1])[0]
        body_left = np.nonzero(grid[:snake_x, snake_y, 1])[0]
        body_down = np.nonzero(grid[snake_x, snake_y + 1:, 1])[0]
        body_up = np.nonzero(grid[snake_x, :snake_y, 1])[0]

        return {
            # body distance if body exists, otherwise wall distance
            "nearest_danger_right":
                int(body_right[0]) + 1
                if len(body_right) > 0
                else (N - snake_x),

            "nearest_danger_left":
                snake_x - int(body_left[-1])
                if len(body_left) > 0
                else (snake_x + 1),

            "nearest_danger_down":
                int(body_down[0]) + 1
                if len(body_down) > 0
                else (N - snake_y),

            "nearest_danger_up":
                snake_y - int(body_up[-1])
                if len(body_up) > 0
                else (snake_y + 1),

            "apple_x": apple_x - snake_x,
            "apple_y": apple_y - snake_y,
            "direction": snake_dir,
        }

    def _bool_encoding(absolute_pos=False):
        base = {
            "nearest_danger_right": _is_danger(snake_x + 1, snake_y),
            "nearest_danger_up":    _is_danger(snake_x,     snake_y - 1),
            "nearest_danger_left":  _is_danger(snake_x - 1, snake_y),
            "nearest_danger_down":  _is_danger(snake_x,     snake_y + 1),
            "direction": snake_dir,
        }
        if absolute_pos:
            base.update({"apple_x": apple_x, "apple_y": apple_y,
                         "snake_x": snake_x, "snake_y": snake_y})
        else:
            base.update({"apple_x": apple_x - snake_x,
                         "apple_y": apple_y - snake_y})
        return base

    if encoding_number.value == 0:
        return _dist_encoding()
    elif encoding_number.value == 1:
        return _bool_encoding(absolute_pos=False)
    elif encoding_number.value == 2:
        return _bool_encoding(absolute_pos=True)
