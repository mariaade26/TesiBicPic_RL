import os
import sys
import optuna
import shutil
import glob
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import gym
from types import SimpleNamespace
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import random
import time

### TRAINING APPROACH T2: CONTINUE SIMULATION ACROSS EPISODES ###

mpl.rcParams['figure.dpi'] = 72

root = os.getcwd()
    
sys.path.append(os.path.join(root, '..'))

from fmi_mlc import fmi_gym
#from fmi_mlc import get_default_parameter

parameter = {}
parameter['seed'] = 1 # seed for reproducibility
parameter['store_data'] = True

np.random.seed(parameter['seed'])
random.seed(parameter['seed'])

dtype = np.float64
parameter['fmu_step_size'] = 15*60
parameter['fmu_path'] = os.path.join(root, 'f_5Zone_Control_SETPOINT.2022.fmu')


parameter['action_names'] = ['Htg-SetP-Sch_1', 'Htg-SetP-Sch_2', 'Htg-SetP-Sch_3', 'Htg-SetP-Sch_4', 'Htg-SetP-Sch_5','Clg-SetP-Sch_1', 'Clg-SetP-Sch_2', 'Clg-SetP-Sch_3', 'Clg-SetP-Sch_4', 'Clg-SetP-Sch_5']
htg_min = 12.8
htg_max = 24.0
clg_min = 24.0
clg_max = 28.0
parameter['action_min'] = np.array([htg_min]*5 + [clg_min]*5)
parameter['action_max'] = np.array([htg_max]*5 + [clg_max]*5)
parameter['observation_names'] = ['Temp_1', 'Temp_2', 'Temp_3', 'Temp_4', 'Temp_5', 'HeatSetPoint_1','HeatSetPoint_2', 'HeatSetPoint_3', 'HeatSetPoint_4', 'HeatSetPoint_5', 'CoolSetPoint_1', 'CoolSetPoint_2', 'CoolSetPoint_3', 'CoolSetPoint_4', 'CoolSetPoint_5','PPD_Space1', 'PPD_Space2', 'PPD_Space3', 'PPD_Space4', 'PPD_Space5', 'Total_PPD','Direct_Rad','Outdoor_Temp','Outdoor_RH','MainCoil_Power','TotalHVAC_Power']
[
    {
        "type": "command",
        "details": {
            "key": "python.setInterpreter"
        }
    }
]

class CustomRewardWrapper(gym.RewardWrapper):
    def __init__(self, env):
        super().__init__(env)
        
    def reward(self, reward):
        # Get current simulation hour
        current_time = self.env.data['time'].values[-1]  # assuming 'time' is in seconds
        hour = (current_time // 3600) % 24
        T_target = 21 if 8 <= hour < 18 else 15

        temps = [self.env.data[f'Temp_{i}'].values[-1] for i in range(1, 6)]
        #reward = -sum(abs(temp - T_target) for temp in temps)
        ww= 1.5 #energy saving weigth
        reward = -(sum(abs(temp - T_target) for temp in temps) +ww* 0.001*self.env.data['TotalHVAC_Power'].values[-1]) # Reward with power consumption
        return reward

class CompatibilityWrapper_4to5(gym.Wrapper): #gym 0.26 wants 5 values returned, fmi-mlc was returning 4
    def step(self,action):
        obs, reward, done, info = self.env.step(action)
        terminated = done
        truncated = False
        return obs, reward, terminated, truncated, info

class CompatibilityWrapper_5to4(gym.Wrapper): #SB3 is expecting 4 values returned
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return obs, reward, done, info

class VirtualEpisodeRewardCallback(BaseCallback):
    def __init__(self, env, save_path: str, episode_duration: int, step_size: int, verbose: int = 0):
        super().__init__(verbose)
        self.env = env 
        self.save_path = save_path
        self.episode_duration = episode_duration
        self.steps_per_episode = episode_duration // step_size
        self.verbose = verbose
        self.episode_rewards = []
        self.current_reward = 0.0
        self.current_steps = 0
        self.episode_count = 0

    def _on_step(self) -> bool:
        reward = float(self.locals["rewards"][0]) if isinstance(self.locals["rewards"], (list, tuple)) else float(self.locals["rewards"])
        self.current_reward += reward
        self.current_steps += 1

        # Quando abbiamo raggiunto un episodio virtuale
        if self.current_steps >= self.steps_per_episode:
            self.episode_count += 1
            self.episode_rewards.append(self.current_reward)

            # Salva tutto su CSV
            df = pd.DataFrame({"episode_reward": self.episode_rewards})
            df.to_csv(self.save_path, index_label="episode")

            if self.verbose > 0:
                print(f"[VirtualCallback] Episodio {self.episode_count} reward = {self.current_reward:.2f}")
                print(f" Current sim time (s): {self.env.data['time'].values[-1]}, Outdoor Temp:")
                print(f" {self.env.data['Outdoor_Temp'].values[-1]}")
            # Reset accumulatore
            self.current_reward = 0.0
            self.current_steps = 0

        return True


def make_env():
    env = fmi_gym(parameter)
    env2 = CompatibilityWrapper_4to5(env)
    env3 = CustomRewardWrapper(env2)
    return CompatibilityWrapper_5to4(env3)


#PARAMETERS SELECTION
letters= ["A6","B6"]# <--- model name (A=2 days, B=1 month); run= "6" # <--- identify different runs
parameter['fmu_start_time'] = 0
ep_durations=[ 24*60*60*2, 31*24*60*60, 24*60*60*(31+28+31)] # <-- episode length(s)
parameter['fmu_final_time'] =24*60*60*(31+28+31) # <-- simulation duration (s)
parameter['ignore_reset '] =True
env_wrap = make_env()

list_n_episodes = [20,50,100,200]
for letter in letters:
    if letter == "A4" or letter == "A6":
        parameter['fmu_episode_duration'] = ep_durations[0]
    elif letter == "B4" or letter == "B6":
        parameter['fmu_episode_duration'] = ep_durations[1]
    # else:
    #     parameter['fmu_episode_duration'] = ep_durations[2]
    ep=0
    for i in list_n_episodes:
        n_episodes = i
        ep += 1
        final_log_dir = f"./model_logs.12/{letter}{ep}_/"
        os.makedirs(final_log_dir, exist_ok=True)
        steps_per_episode = int(parameter['fmu_episode_duration'] // parameter['fmu_step_size'])
        total_timesteps = n_episodes * steps_per_episode
        model = SAC(
                "MlpPolicy", env_wrap,
                train_freq=1,
                tensorboard_log=final_log_dir,
                verbose=0
            )

        reward_callback = VirtualEpisodeRewardCallback(
            env=env_wrap,
            save_path=f"{final_log_dir}/TrainRewards.csv",
            episode_duration=parameter['fmu_episode_duration'],
            step_size=parameter['fmu_step_size'],
            verbose=0
        )
        start_time = time.time()
        model.learn(total_timesteps=total_timesteps, callback=reward_callback)
        end_time = time.time()
        elapsed = end_time - start_time
        elapsed_hms = time.strftime("%H:%M:%S", time.gmtime(elapsed))

        ##SAVE TRAINING TIME LOG
        # write_header = not os.path.isfile("training_time.csv")
        # with open("training_time.csv", "a") as f:
        #     if write_header:
        #         f.write("Training session,Total timesteps,Training duration (h:m:s)\n")
        #     f.write(f"{letter}{ep},{total_timesteps},{elapsed_hms}\n")

        model.save(f"{final_log_dir}/model.zip")
        env_wrap.close()

