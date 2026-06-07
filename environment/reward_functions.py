from enum import Enum

class Event(Enum):
    apple_taken = 0
    collision = 1   # body or wall
    nothing = 2

def get_reward(event: Event):
    if event.value == 0:
        return +1.0
    if event.value == 1:
        return -1.0
    if event.value == 2:
        return -0.01
