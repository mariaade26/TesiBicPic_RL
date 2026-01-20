import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import gym
from stable_baselines3 import SAC
from types import SimpleNamespace
import random

### DEPLOYMENT FOR TESTING ###

mpl.rcParams['figure.dpi'] = 72

root = os.getcwd()
    
sys.path.append(os.path.join(root, '..'))

from fmi_mlc import fmi_gym
#from fmi_mlc import get_default_parameter

parameter = {}
parameter['seed'] = 1
parameter['store_data'] = True

np.random.seed(parameter['seed'])
random.seed(parameter['seed'])

dtype = np.float64
parameter['fmu_step_size'] = 15*60
parameter['fmu_path'] = os.path.join(root, 'f_5Zone_Control_SETPOINT.2023.fmu')
parameter['fmu_start_time'] = 0
parameter['fmu_final_time'] =24*60*60*(31+28+31) # test for 3 months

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
        #reward = -sum(abs(temp - T_target) for temp in temps) # Simple reward (just T diff)
        ww= 1.5 #energy saving weigth
        reward = -(sum(abs(temp - T_target) for temp in temps) + ww*0.001*self.env.data['TotalHVAC_Power'].values[-1]) # Reward with power consumption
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

env = fmi_gym(parameter)
env2= CompatibilityWrapper_4to5(env)
env3 = CustomRewardWrapper(env2)
env_wrap = CompatibilityWrapper_5to4(env3)

# -----------Configuration of the model to test-----------
run= "4" # <- it identifies the training run for each configuration
letters= ["A","B","C"] # <---  episodes length - model name 
for letter in letters:
    for i in range (1,5): # <--- identify different episodes length
        model_path = f"./model_logs.12/{letter}{run}{i}_/model.zip"  
        output_csv = f"./model_logs.12/{letter}{run}{i}_/Test_results.csv"
        if os.path.exists(output_csv):
            os.remove(output_csv)

    # -------------------------------------------------------------- 
        model = SAC.load(model_path, env=env_wrap)

        #TESTING
        obs = env_wrap.reset()
        done = False
        rewards = [0]

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done ,info = env_wrap.step(action)
            rewards.append(reward)

            if done:
                res = env_wrap.env.data.copy(deep=True)
        env_wrap.close()



        # Save results to CSV
        res["reward"] = rewards
        res.index = [pd.to_datetime("2023-01-01") + pd.to_timedelta(s, unit="s") for s in res["time"]]
        res.to_csv(output_csv, index_label="Date")

