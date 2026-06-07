from gymnasium.envs.registration import register

register(
    id="snake_game/SnakeGame-v0",
    entry_point="snake_game.environment:SnakeEnv",
)
