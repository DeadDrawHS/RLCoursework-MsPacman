
import gymnasium as gym


class PacmanRewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        death_penalty=-2,
        time_penalty=0,
        max_deaths=1,
        no_movement_penalty=0,
        stuck_steps=3
    ):
        super().__init__(env)

        self.death_penalty = death_penalty
        self.time_penalty = time_penalty
        self.max_deaths = max_deaths
        self.no_movement_penalty = no_movement_penalty
        self.stuck_steps = stuck_steps

        self.previous_lives = 0
        self.deaths = 0
        self.previous_position = None
        self.stationary_steps = 0
        self.movement_started = False
        self.movement_actions = {
            index
            for index, meaning in enumerate(env.unwrapped.get_action_meanings())
            if meaning != "NOOP" and any(
                direction in meaning
                for direction in ("UP", "DOWN", "LEFT", "RIGHT")
            )
        }

    def _player_position(self):
        ram = self.env.unwrapped.ale.getRAM()
        return int(ram[10]), int(ram[16])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.previous_lives = self.env.unwrapped.ale.lives()
        self.deaths = 0
        self.previous_position = self._player_position()
        self.stationary_steps = 0
        self.movement_started = False

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Small penalty for every step
        reward += self.time_penalty

        # Check whether Pac-Man has lost a life
        current_lives = self.env.unwrapped.ale.lives()
        current_position = self._player_position()
        lost_life = current_lives < self.previous_lives

        if lost_life:
            reward += self.death_penalty
            self.deaths += self.previous_lives - current_lives
            self.stationary_steps = 0
            self.movement_started = False
        elif current_position != self.previous_position:
            self.movement_started = True
            self.stationary_steps = 0
        elif action in self.movement_actions and self.movement_started:
            self.stationary_steps += 1
            if self.stationary_steps >= self.stuck_steps:
                reward += self.no_movement_penalty
        else:
            self.stationary_steps = 0

        self.previous_lives = current_lives
        self.previous_position = current_position

        if self.deaths >= self.max_deaths:
            terminated = True

        info["lives"] = current_lives
        info["deaths"] = self.deaths
        info["raw_reward"] = reward
        info["life_lost"] = lost_life

        return obs, reward, terminated, truncated, info
