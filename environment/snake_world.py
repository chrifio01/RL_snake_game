import numpy as np

import gymnasium as gym
from gymnasium import spaces
import pygame
from typing import Tuple
from itertools import product
import copy
from .utils import BodyPart, validate_grid_and_tail, validate_init_options, init_grid, init_tail
from .state_encodings import get_observation_space, EncodingNum, env_params2state
from .reward_functions import get_reward, Event
from enum import Enum

class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3

RENDER_FPS = 4

class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": RENDER_FPS}

    def __init__(
            self, 
            N: int, 
            snake_init_pos: Tuple[int, int], 
            apple_init_pos: Tuple[int, int],
            snake_init_dir: int,
            encoding_number: EncodingNum,
            window_size: int = 512,
            render_mode = None,
            initial_grid: np.ndarray = None,
            tail: BodyPart = None,
            last_tail_pos: Tuple[int, int] = None,
            body_growth_rate_per_px: int = 1
            ):
        self._init_env_vars(N, body_growth_rate_per_px, encoding_number, snake_init_pos, apple_init_pos, snake_init_dir, initial_grid, tail, last_tail_pos)

        # useful to reset to default
        self._snake_init_pos = snake_init_pos
        self._apple_init_pos = apple_init_pos
        self._snake_init_dir = snake_init_dir
        self._initial_grid = copy.deepcopy(self._grid)
        self._initial_tail = copy.deepcopy(self._tail)
        self._initial_last_tail_pos = self._last_tail_pos

        self._init_gym(self._encoding_number, self._N, render_mode)
        self._init_pygame(window_size)
        self._init_human_mode()

        # always init to 0
        self._score = 0
        self._death_cause = None

        # saving cartesian product of NxN to save time when generating new apple
        self._all_grid_pos = np.array(list(product(range(N), range(N)))).astype(np.uint8)

    def _init_human_mode(self):
        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None

    def _init_gym(self, encoding_number: EncodingNum, N: int, render_mode: str):
        # gym init
        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2,
        # i.e. MultiDiscrete([size, size]).
        self.observation_space = get_observation_space(encoding_number, N)

        # it has 4 actions, corresponding to "right", "up", "left", "down", "right"
        self.action_space = spaces.Discrete(4)
        """
        The following dictionary maps abstract actions from `self.action_space` to 
        the direction we will walk in if that action is taken.
        i.e. 0 corresponds to "right", 1 to "up" etc.
        """
        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, -1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, 1]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"], "Wrong render mode passed"
        self.render_mode = render_mode

    def _init_pygame(self, window_size: int):
        self.window_size = window_size  # The size of the PyGame window

    def _init_env_vars(self,
                      N: int,
                      body_growth_rate_per_px: int,
                      encoding_number: EncodingNum,
                      snake_init_pos: Tuple[int, int],
                      apple_init_pos: Tuple[int, int],
                      snake_init_dir: int,
                      initial_grid: np.ndarray = None,
                      initial_tail: BodyPart = None,
                      initial_last_tail_pos: Tuple[int, int] = None
                      ):

        validate_init_options(N, snake_init_pos, apple_init_pos, snake_init_dir, body_growth_rate_per_px)
        # init vars
        self._N = N
        self._encoding_number = encoding_number
        self._snake_x, self._snake_y = snake_init_pos
        self._apple_x, self._apple_y = apple_init_pos
        self._body_growth_rate_per_px = body_growth_rate_per_px
        self._current_dir = snake_init_dir
        # init grid and tail
        self._grid = initial_grid.copy() if initial_grid is not None else init_grid(N, snake_init_pos, apple_init_pos)

        self._tail = copy.deepcopy(initial_tail) if initial_tail is not None else None
        self._last_tail_pos = initial_last_tail_pos
        if initial_tail is None:
            self._tail, self._last_tail_pos = init_tail(snake_init_pos)

        validate_grid_and_tail(self._grid, snake_init_pos, apple_init_pos, self._tail, self._last_tail_pos)
        # set current state
        self._current_state = env_params2state(encoding_number, snake_init_pos, snake_init_dir, apple_init_pos, self._N, self._grid)

    def _get_info(self):
        return {"apple_x": self._apple_x, "apple_y": self._apple_y, "grid": self._grid, "snake_x": self._snake_x, "snake_y": self._snake_y, "current_dir": self._current_dir, "score": self._score, "death_cause": self._death_cause}

    def _get_obs(self):
        return self._current_state
    
    def _is_apple_collision(self):
        # after the move
        return self._apple_x == self._snake_x and self._apple_y == self._snake_y
    
    def _is_wall_collision(self, direction: np.ndarray):
        updated_snake_x, updated_snake_y = self._snake_x + direction[0], self._snake_y + direction[1]
        return updated_snake_x == -1 or updated_snake_x == self._N or updated_snake_y == -1 or updated_snake_y == self._N
    
    def _is_body_collision(self, direction: np.ndarray):
        return self._grid[self._snake_x + direction[0], self._snake_y + direction[1], 1] == True
    
    def _eat_apple(self):
        # body growth
        tail_x, tail_y = self._last_tail_pos
        self._grid[tail_x, tail_y, 1] = True

        new_tail = BodyPart(*self._last_tail_pos, next=self._tail)
        self._tail = new_tail

        # destroy previous apple
        self._grid[self._apple_x, self._apple_y, 2] = False

        # after move
        new_apple_x, new_apple_y = self._generate_new_apple()

        return new_apple_x, new_apple_y


    def _generate_new_apple(self):
        # find all empty cells: no head, no body, no apple
        occupied = self._grid.any(axis=2)  # NxN bool: True if any channel is set
        empty_positions = np.argwhere(~occupied)  # shape (k, 2)
        if len(empty_positions) == 0:
            return None, None  # grid is full, game should already be terminal
        idx = self.np_random.integers(len(empty_positions)) # to use gym seed
        return tuple(empty_positions[idx])

    def _is_game_complete(self):
        # grid is full when no empty cells remain
        return np.sum(self._grid[:, :, 1]) + 1 == self._N ** 2
        # body cells + head cell == total cells

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        if not options:
            self._init_env_vars(self._N, self._body_growth_rate_per_px, self._encoding_number, self._snake_init_pos, self._apple_init_pos,
                                self._snake_init_dir, self._initial_grid, self._initial_tail, self._initial_last_tail_pos)
        else:
            valid_keys =  ["snake_init_pos", "apple_init_pos", "snake_init_dir", "initial_grid", "initial_tail", "initial_last_tail_pos"]
            for k in valid_keys:
                if k not in options.keys():
                    raise KeyError("Missing key {} in options".format(k))
            N, snake_init_pos, apple_init_pos, snake_init_dir, initial_grid, initial_tail, initial_last_tail_pos = self._N, options["snake_init_pos"], options["apple_init_pos"], options["snake_init_dir"], options["initial_grid"], options["initial_tail"], options["initial_last_tail_pos"]
            self._init_env_vars(N, self._body_growth_rate_per_px, self._encoding_number, snake_init_pos, apple_init_pos, snake_init_dir, initial_grid, initial_tail, initial_last_tail_pos)

        self._score = 0
        self._death_cause = None

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        self._current_dir = action if ((action + 2) % 4 != self._current_dir) else self._current_dir  # check for opposite direction
        direction = self._action_to_direction[self._current_dir ]

        # first check for body collision
        if self._is_wall_collision(direction):
            self._death_cause = "wall"
            reward = get_reward(Event.collision)
            return self._get_obs(), reward, True, False, self._get_info()

        if self._is_body_collision(direction):
            self._death_cause = "self"
            reward = get_reward(Event.collision)
            return self._get_obs(), reward, True, False, self._get_info()

        # update movement
        old_snake_x, old_snake_y = self._snake_x, self._snake_y
        self._snake_x += direction[0]
        self._snake_y += direction[1]

        # update grid
        self._grid[old_snake_x, old_snake_y, 0] = False # old head removed
        self._grid[self._snake_x, self._snake_y, 0] = True  # new head

        # update body and tail
        old_tail_pos = self._tail.pos

        self._last_tail_pos = old_tail_pos
        self._tail.move(direction)

        # reassign body
        # clear body layer
        self._grid[:, :, 1] = False

        # mark body from linked list
        node = self._tail
        while node is not None:
            if node._next is not None:  # head should not be in the body grid
                self._grid[*node.pos, 1] = True
            node = node._next

        # then check for apple collision
        if self._is_apple_collision():
            # now update apple and grid
            new_ax, new_ay = self._eat_apple()
            terminated = self._is_game_complete()
            reward = get_reward(Event.apple_taken)
            self._score += 1

            if terminated:
                self._death_cause = "completed"
                # board completely filled, no next state needed
                return self._get_obs(), reward, True, False, self._get_info()

            self._apple_x, self._apple_y = new_ax, new_ay
            self._grid[new_ax, new_ay, 2] = True

            # after creating new apple
            self._current_state = env_params2state(self._encoding_number, (self._snake_x, self._snake_y), self._current_dir,
                                             (self._apple_x, self._apple_y), self._N, self._grid)


            return self._get_obs(), reward, terminated, False, self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        self._current_state = env_params2state(self._encoding_number, (self._snake_x, self._snake_y), self._current_dir,
                                         (self._apple_x, self._apple_y), self._N, self._grid)
        reward = get_reward(Event.nothing)

        return self._get_obs(), reward, False, False, self._get_info()

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
            pygame.display.set_caption("RL Snake Game")

        if self.clock is None:
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((20, 20, 20))

        cell_size = self.window_size / self._N

        # Draw body
        body_cells = np.argwhere(self._grid[:, :, 1])
        for x, y in body_cells:
            pygame.draw.rect(
                canvas,
                (0, 180, 0),
                pygame.Rect(x * cell_size, y * cell_size, cell_size, cell_size),
            )

        # Draw head
        pygame.draw.rect(
            canvas,
            (0, 255, 0),
            pygame.Rect(
                self._snake_x * cell_size,
                self._snake_y * cell_size,
                cell_size,
                cell_size,
            ),
        )

        # Draw eyes
        eye_radius = max(1, int(cell_size * 0.13))
        pupil_radius = max(1, int(cell_size * 0.07))
        pupil_shift = int(cell_size * 0.06)

        dir_to_offset = {
            Actions.right.value: (1, 0),
            Actions.up.value: (0, -1),
            Actions.left.value: (-1, 0),
            Actions.down.value: (0, 1),
        }
        dir_to_eye_spread = {
            Actions.right.value: [(0, -1), (0, 1)],
            Actions.up.value: [(-1, 0), (1, 0)],
            Actions.left.value: [(0, -1), (0, 1)],
            Actions.down.value: [(-1, 0), (1, 0)],
        }

        cx = self._snake_x * cell_size + cell_size / 2
        cy = self._snake_y * cell_size + cell_size / 2
        spread = cell_size * 0.22
        forward_shift = cell_size * 0.18
        fwd_dx, fwd_dy = dir_to_offset[self._current_dir]

        for perp_dx, perp_dy in dir_to_eye_spread[self._current_dir]:
            ex = int(cx + fwd_dx * forward_shift + perp_dx * spread)
            ey = int(cy + fwd_dy * forward_shift + perp_dy * spread)
            pygame.draw.circle(canvas, (255, 255, 255), (ex, ey), eye_radius)
            px = ex + fwd_dx * pupil_shift
            py = ey + fwd_dy * pupil_shift
            pygame.draw.circle(canvas, (20, 20, 20), (px, py), pupil_radius)

        # Draw apple
        pygame.draw.rect(
            canvas,
            (255, 0, 0),
            pygame.Rect(
                self._apple_x * cell_size,
                self._apple_y * cell_size,
                cell_size,
                cell_size,
            ),
        )

        # Grid lines (drawn last, on top of everything)
        for i in range(self._N + 1):
            pygame.draw.line(
                canvas, (60, 60, 60),
                (0, i * cell_size), (self.window_size, i * cell_size), width=1,
            )
            pygame.draw.line(
                canvas, (60, 60, 60),
                (i * cell_size, 0), (i * cell_size, self.window_size), width=1,
            )

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)),
                axes=(1, 0, 2),
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
