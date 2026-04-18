import numpy as np

class WarehouseEnv:
    """
    4x4 warehouse grid MDP for reinforcement learning.
    The agent does NOT have access to the transition model or
    reward function. It can only observe (state, action, reward,
    next_state, done) tuples through interaction.
    States are (x, y) tuples with x in {0..3}, y in {0..3}.
    Actions: 0=North, 1=South, 2=West, 3=East.
    Transitions: 80% intended direction, 10% each perpendicular.
    """
    GRID_W = 4
    GRID_H = 4
    GOAL = (3, 3)       # +1 reward
    HAZARD = (3, 2)     # -1 reward
    TERMINALS = {(3, 3), (3, 2)}
    ACTIONS = [(0, 1), (0, -1), (-1, 0), (1, 0)]  # N, S, W, E
    ACTION_NAMES = ['N', 'S', 'W', 'E']
    N_ACTIONS = 4
    LIVING_REWARD = -0.04
    START = (0, 0)

    def __init__(self):
        self.state = self.START

    def reset(self):
        """Reset to start state and return it."""
        self.state = self.START
        return self.state

    def get_all_states(self):
        """Return all non-terminal states."""
        return [(x, y) for x in range(self.GRID_W)
                for y in range(self.GRID_H)
                if (x, y) not in self.TERMINALS]

    def step(self, action):
        """Take action, return (next_state, reward, done).
        Reward convention: r = R(s'), the reward for entering the
        next state (Section 7.1.4: Returns and Value Functions).
        """
        if self.state in self.TERMINALS:
            return self.state, 0.0, True
        # Stochastic transitions (80/10/10)
        intended = self.ACTIONS[action]
        if action in (0, 1):  # N or S
            perps = [self.ACTIONS[2], self.ACTIONS[3]]
        else:                  # W or E
            perps = [self.ACTIONS[0], self.ACTIONS[1]]
        r = np.random.random()
        if r < 0.8:
            move = intended
        elif r < 0.9:
            move = perps[0]
        else:
            move = perps[1]
        nx = max(0, min(self.GRID_W - 1, self.state[0] + move[0]))
        ny = max(0, min(self.GRID_H - 1, self.state[1] + move[1]))
        next_state = (nx, ny)
        if next_state == self.GOAL:
            reward, done = 1.0, True
        elif next_state == self.HAZARD:
            reward, done = -1.0, True
        else:
            reward, done = self.LIVING_REWARD, False
        self.state = next_state
        return next_state, reward, done
