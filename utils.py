import copy
import random
import numpy as np

from environment.snake_world import SnakeEnv, EncodingNum, Actions
from environment.utils import BodyPart


_FOUR_DELTAS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

_DELTA_TO_ACTION = {
    ( 1,  0): Actions.right.value,
    (-1,  0): Actions.left.value,
    ( 0, -1): Actions.up.value,
    ( 0,  1): Actions.down.value,
}

_ALL_ACTIONS = list(_DELTA_TO_ACTION.values())


def _make_encoder(encoding: EncodingNum, N: int):
    """
    Return (n_states, obs_to_index) for the given encoding.

    obs_to_index is a function that maps states to q-table indexes.
    n_states are the total entries of the q-table.
    """
    if encoding == EncodingNum.E1:
        sizes = [N, N, N, N, 2*N-1, 2*N-1, 4]   # sizes of each dim of encoding E1

        def obs_to_index(obs: dict) -> int:
            fields = [
                int(obs["nearest_danger_right"]) - 1,   # [1..N]  -> [0..N-1]
                int(obs["nearest_danger_up"])    - 1,
                int(obs["nearest_danger_left"])  - 1,
                int(obs["nearest_danger_down"])  - 1,
                int(obs["apple_x"]) + (N - 1),          # [-(N-1)..N-1] -> [0..2N-2]
                int(obs["apple_y"]) + (N - 1),
                int(obs["direction"]),
            ]
            idx, m = 0, 1
            for val, size in zip(reversed(fields), reversed(sizes)):
                idx += val * m
                m   *= size
            return idx

    elif encoding == EncodingNum.E2:
        sizes = [2, 2, 2, 2, 2*N-1, 2*N-1, 4]      # sizes of each dim of encoding E2

        def obs_to_index(obs: dict) -> int:
            fields = [
                int(obs["nearest_danger_right"]),
                int(obs["nearest_danger_up"]),
                int(obs["nearest_danger_left"]),
                int(obs["nearest_danger_down"]),
                int(obs["apple_x"]) + (N - 1),
                int(obs["apple_y"]) + (N - 1),
                int(obs["direction"]),
            ]
            idx, m = 0, 1
            for val, size in zip(reversed(fields), reversed(sizes)):
                idx += val * m
                m   *= size
            return idx

    elif encoding == EncodingNum.E3:
        sizes = [2, 2, 2, 2, N, N, N, N, 4]    # sizes of each dim of encoding E3

        def obs_to_index(obs: dict) -> int:
            fields = [
                int(obs["nearest_danger_right"]),
                int(obs["nearest_danger_up"]),
                int(obs["nearest_danger_left"]),
                int(obs["nearest_danger_down"]),
                int(obs["apple_x"]),
                int(obs["apple_y"]),
                int(obs["snake_x"]),
                int(obs["snake_y"]),
                int(obs["direction"]),
            ]
            idx, m = 0, 1
            for val, size in zip(reversed(fields), reversed(sizes)):
                idx += val * m
                m   *= size
            return idx

    n_states = 1
    for s in sizes:
        n_states *= s

    return n_states, obs_to_index

def make_env_from_state(state: dict, encoding: EncodingNum, N: int) -> SnakeEnv:
    """
    Instantiate a fresh SnakeEnv from one pre-generated state dict.
    """
    return SnakeEnv(
        N=N,
        snake_init_pos=state["snake_init_pos"],
        apple_init_pos=state["apple_init_pos"],
        snake_init_dir=state["snake_init_dir"],
        encoding_number=encoding,
        initial_grid=state["initial_grid"].copy(),              # numpy copy
        tail=copy.deepcopy(state["initial_tail"]),              # linked list copy
        last_tail_pos=state["initial_last_tail_pos"],
    )


def random_initial_state(N: int):
    # 1. Random head
    hx = random.randrange(N)
    hy = random.randrange(N)
    head = (hx, hy)

    target_length = random.randint(0, N * N - 1)

    visited = {head}
    walk = [head]

    # 2. Self-avoiding random walk
    #
    # First step is constrained: b1 must be reachable and in-bounds.
    # Subsequent steps are free (any unvisited neighbour).
    if target_length > 0:
        # pick b1 from valid in-bounds neighbours only
        first_neighbours = [
            (hx + dx, hy + dy)
            for dx, dy in _FOUR_DELTAS
            if 0 <= hx + dx < N and 0 <= hy + dy < N
        ]
        if first_neighbours:
            b1 = random.choice(first_neighbours)
            visited.add(b1)
            walk.append(b1)

            # continue walk freely from b1 onward
            while len(walk) < target_length:
                cx, cy = walk[-1]
                neighbours = [
                    (cx + dx, cy + dy)
                    for dx, dy in _FOUR_DELTAS
                    if 0 <= cx + dx < N
                    and 0 <= cy + dy < N
                    and (cx + dx, cy + dy) not in visited
                ]
                if not neighbours:
                    break
                nxt = random.choice(neighbours)
                visited.add(nxt)
                walk.append(nxt)

    body_cells = walk[1:]   # may be empty

    # 3. Direction = opposite of into-body direction
    #    i.e. the snake is naturally moving away from its first body cell
    if not body_cells:
        direction = random.choice(_ALL_ACTIONS)
    else:
        b1 = body_cells[0]
        into_body_delta = (b1[0] - hx, b1[1] - hy)
        into_body_action = _DELTA_TO_ACTION[into_body_delta]
        direction = (into_body_action + 2) % 4  # opposite = away from body

    # 4. Apple
    free_cells = [
        (x, y)
        for x in range(N)
        for y in range(N)
        if (x, y) not in visited
    ]
    apple = random.choice(free_cells)

    # 5. Grid
    grid = np.zeros((N, N, 3), dtype=bool)
    grid[hx, hy, 0] = True
    for bx, by in body_cells:
        grid[bx, by, 1] = True
    grid[apple[0], apple[1], 2] = True

    # 6. Tail linked list: tip -> ... -> b1 -> head(_next=None)
    if not body_cells:
        tail = BodyPart(hx, hy)
        last_tail_pos = head
    else:
        # build from b1 toward tip by prepending
        # start with head as the innermost node (b1 will point to it)
        head_node = BodyPart(hx, hy, next=None)
        node = head_node
        for bx, by in body_cells:          # b1 first ... tip last
            node = BodyPart(bx, by, next=node)
        # node is now: tip -> ... -> b1 -> head_node
        tail = node
        last_tail_pos = body_cells[-1]     # tip position

    return head, apple, direction, grid, tail, last_tail_pos

def generate_episode_states(n_episodes: int, N: int, seed: int) -> list[dict]:
    """
    Pre-generate one random initial state per episode under a fixed seed.

    States are stored as plain dicts of constructor arguments so each
    encoding run can reconstruct an identical SnakeEnv independently.
    The caller's RNG state is saved and restored so this call does not
    affect the randomness of subsequent training runs.
    """
    saved = random.getstate()
    random.seed(seed)

    states = []
    for _ in range(n_episodes):
        head, apple, direction, grid, tail, last_tail_pos = random_initial_state(N)
        states.append({
            "snake_init_pos":        head,
            "apple_init_pos":        apple,
            "snake_init_dir":        direction,
            "initial_grid":          grid,
            "initial_tail":          tail,
            "initial_last_tail_pos": last_tail_pos,
        })

    random.setstate(saved)
    print(f"Pre-generated {n_episodes:,} episode states  (seed={seed})")
    return states
