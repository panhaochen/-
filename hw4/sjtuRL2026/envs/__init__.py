from gym.envs.registration import register

def register_envs():
    register(
        id='cheetah-sjtuRL2026-v0',
        entry_point='sjtuRL2026.envs.cheetah:HalfCheetahEnv',
        max_episode_steps=1000,
    )
    register(
        id='obstacles-sjtuRL2026-v0',
        entry_point='sjtuRL2026.envs.obstacles:Obstacles',
        max_episode_steps=500,
    )
    register(
        id='reacher-sjtuRL2026-v0',
        entry_point='sjtuRL2026.envs.reacher:Reacher7DOFEnv',
        max_episode_steps=500,
    )
