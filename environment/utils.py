import numpy as np
from typing import Tuple

class BodyPart:
    """
    Linked list for the body.
    """
    def __init__(self, pos_x: int, pos_y: int, next = None):
        self._pos_x = pos_x
        self._pos_y = pos_y
        self._next = next

    @property
    def pos(self):
        return self._pos_x, self._pos_y
    
    @pos.setter
    def pos(self, new_pos):
        self._pos_x, self._pos_y = new_pos

    def move(self, direction: np.ndarray):
        """
        Move based on next body part
        """
        if self._next:
            self.pos = self._next.pos
            self._next.move(direction)
        else:
            # if it's head
            self._pos_x += int(direction[0])
            self._pos_y += int(direction[1])


def validate_grid_and_tail(grid: np.ndarray, snake_pos: Tuple[int, int], apple_pos: Tuple[int, int], tail: BodyPart,
                           last_tail_pos: Tuple[int, int]):
    if np.count_nonzero(grid[:, :, 0]) != 1:  # validate only one head
        raise ValueError("More than one head detected in grid")
    if np.count_nonzero(grid[:, :, 2]) != 1:  # validate only one apple
        raise ValueError("More than one apple detected in grid")

    snake_x, snake_y = snake_pos
    if not grid[snake_x, snake_y, 0]:
        raise ValueError(
            "Head cell in grid does not match snake_pos ({}, {}). "
            "grid[{}, {}, 0] is False.".format(snake_x, snake_y, snake_x, snake_y)
        )
    apple_x, apple_y = apple_pos
    if not grid[apple_x, apple_y, 2]:
        raise ValueError(
            "Apple cell in grid does not match apple_pos ({}, {}). "
            "grid[{}, {}, 2] is False.".format(apple_x, apple_y, apple_x, apple_y)
        )

    # verify apple and snake do not collide
    if np.sum(grid[:, :, 0] + grid[:, :, 2]) == 1:
        raise ValueError("Apple and snake is colliding")

    # validate body
    body_grid = grid[:, :, 1]
    if body_grid[snake_x, snake_y] == 1:
        raise ValueError("Body cannot collide with head")
    if body_grid[apple_x, apple_y] == 1:
        raise ValueError("Body cannot collide with apple")

    if tail.pos == snake_pos:
        if np.sum(body_grid) != 0:
            raise ValueError("Found body parts without tail (it's the head)")
    else:
        node = tail
        tail_length = 0
        while True:
            x, y = node.pos
            if body_grid[x, y] == 0 and node._next is not None: # ensure to check only body part and not head
                raise ValueError(
                    "Body part not found in grid at position ({}, {})".format(x, y)
                )
            tail_length += 1
            if node._next is None:
                break
            node = node._next

        grid_body_count = int(np.sum(body_grid))
        if grid_body_count != tail_length - 1:  # head not included in grid body
            raise ValueError(
                "Mismatch between body cells in grid ({}) and tail list length ({}). "
                "Every body cell must have a corresponding node in the tail linked list.".format(
                    grid_body_count, tail_length
                )
            )

    # tail validation
    if last_tail_pos != tail.pos:
        x_tail, y_tail = tail.pos
        x_last_tail, y_last_tail = last_tail_pos
        tails_manhattan_distance = abs(x_tail - x_last_tail) + abs(y_tail - y_last_tail)
        if tails_manhattan_distance > 1:
            raise ValueError(
                "Tail last pos found at ({}, {}). Not valid for tail pos ({}, {})".format(*last_tail_pos, *tail.pos))


def validate_init_options(N: int, snake_init_pos: Tuple[int, int], apple_init_pos: Tuple[int, int], snake_init_dir: int, body_growth_rate_per_px: int):
    snake_x, snake_y = snake_init_pos  # this identifies the head of the snake
    if snake_x >= N or snake_x < 0 or snake_y >= N or snake_y < 0:
        raise ValueError("Grid of size {}x{}, index exceeded for snake's init position (x: {}, y: {})".format(N, N, snake_x, snake_y))
    apple_x, apple_y = apple_init_pos
    if apple_x >= N or apple_x < 0 or apple_y <0 or apple_y >= N:
        raise ValueError("Grid of size {}x{}, index exceeded for apple's init position (x: {}, y: {})".format( N, N, apple_x, apple_y))
    # validate init direction
    if snake_init_dir not in range(4):
        raise ValueError("Possible init dir are 0: R, 1: U, 2: L and 3: D. Passed {}".format(snake_init_dir))

    # validate body growth rate
    if body_growth_rate_per_px < 1 or body_growth_rate_per_px >= N:
        raise ValueError("Invalid body_growth_rate_per_px: {}".format(body_growth_rate_per_px))

def init_grid(N: int, snake_pos: Tuple[int, int], apple_pos: Tuple[int, int]):
    snake_x, snake_y = snake_pos
    apple_x, apple_y = apple_pos
    # init grid
    grid = np.zeros(shape=(N, N, 3), dtype=np.bool)
    # index [x,y,0] for snake's head pos
    grid[snake_x, snake_y, 0] = True
    # index [x,y,1] for snake body
    # no body at the beginning -> body != head
    # index [x,y,2] for apple's pos
    grid[apple_x, apple_y, 2] = True
    return grid

def init_tail(snake_pos: Tuple[int, int]):
    snake_x, snake_y = snake_pos
    # init linked list for body
    tail = BodyPart(snake_x, snake_y)  # current tail is the head
    last_tail_pos = tail.pos  # for body growth
    return tail, last_tail_pos
