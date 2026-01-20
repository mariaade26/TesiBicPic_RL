import numpy as np
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

fmu_step_size = 15*60  # seconds


res_baseline = pd.read_csv("Default (baseline) dati/5zone_setpoint_default_elena.csv", index_col='Time')

# #Load simulation results- casi con grid search
# letter= "b0" # <---  episodes length
# n= "1" # <---  number of episodes
# trial= "1" # <--- train frequency
# res = pd.read_csv(f"./model_logs.01/{letter}{n}_/{trial}_/Test_results.csv", index_col='Date', parse_dates=True)
# res_train = pd.read_csv(f"./model_logs.01/{letter}{n}_/{trial}_/TrainRewards.csv", index_col='episode')

# # Load simulation results- solo una train frequency
letter= "A0" # <---  episodes length
n= "4" # <---  number of episodes
res = pd.read_csv(f"./model_logs.02/{letter}{n}_/Test_results.csv", index_col='Date', parse_dates=True)
res_train = pd.read_csv(f"./model_logs.02/{letter}{n}_/TrainRewards.csv", index_col='episode')


# Filter data for analysis
#res_occ = res[(res.index.hour >= 8) & (res.index.hour <= 17)]
selected_start_day = "2023-03-10"  # Start day
selected_end_day = "2023-03-13"    # End day (inclusive)
selected_day = f"{selected_start_day}_to_{selected_end_day}"
start_datetime = pd.to_datetime("2023-01-01")
res_baseline["Datetime"] = [start_datetime + pd.Timedelta(seconds=int(sec)) for sec in res_baseline.index]
res_baseline.set_index("Datetime", inplace=True)
mask_b = (res_baseline.index.date >= pd.to_datetime(selected_start_day).date()) & (res_baseline.index.date <= pd.to_datetime(selected_end_day).date())
res_dbaseline = res_baseline[mask_b]

mask = (res.index.date >= pd.to_datetime(selected_start_day).date()) & (res.index.date <= pd.to_datetime(selected_end_day).date())
res_day = res[mask]


#PLOTTING

# Plot training reward over episodes
plt.figure(figsize=(30,15))
plt.plot(res_train.index, res_train['episode_reward'], label='Episode Reward', marker='o', markersize=10, linestyle='-',linewidth=5)
plt.xticks(fontsize=24)
plt.yticks(fontsize=24)
plt.xlabel("Episode", fontsize=30)
plt.ylabel("Cumulative Reward", fontsize=30)
plt.savefig(f"Training_Reward_{letter}{n}.png")
plt.close()


# #Policy actions (setpoints) for one day 
# plt.figure(figsize=(10,5))
# plt.plot(res_dbaseline.index, res_dbaseline[f"HeatSetPoint_{1}"], label=f"baseline", linestyle="--")
# for i in range(1, 2):
#     plt.plot(res_day.index, res_day[f"HeatSetPoint_{i}"], label=f"HeatSetPoint_{i}")

# plt.xlabel("Time")
# plt.ylabel("Heating setpoint [°C]")
# plt.title(f"Heating setpoint {i} chosen by the agent- "+selected_day)
# plt.legend()
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"HtgSetp_SAC.{letter}{n}.{selected_day}.png")
# plt.close()

#Zone temperatures for selected days 
font_size = 14  # set your desired font size
plt.rcParams.update({'font.size': font_size})
plt.figure(figsize=(11,7))
for i in range(1, 2):
    plt.plot(res_day.index, res_day[f"Temp_{i}"], label=f"Temp_{i}", color="green")
    plt.plot(res_dbaseline.index, res_dbaseline[f"Temp_{i}"], label=f"Temp_{i}_baseline", linestyle="--")
    T_target = [21 if 8 <= ts.hour < 18 else 15 for ts in res_day.index]
plt.plot(res_day.index, T_target, label="T_target", color="black")
plt.plot(res_day.index, res_day["Outdoor_Temp"], label="Outdoor_Temp", linestyle=":", color="brown")
plt.xlabel("Time ")
plt.ylabel("Zone Temperature [°C]")
plt.title(f"Thermal zone {i} – "+ selected_start_day + " to " + selected_end_day)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"ZoneTemps_{letter}{n}.{selected_day}.png")
plt.close()

# #"Reward"
# plt.figure(figsize=(10,5))
# zone_mean = res_day[[f"Temp_{i}" for i in range(1, 6)]].mean(axis=1)
# T_target = [21 if 8 <= ts.hour < 18 else 15 for ts in res_day.index]
# diff = np.abs(zone_mean - T_target)
# plt.plot(res_day.index, diff)
# plt.plot(res_day.index, [1]*len(res_day.index), linestyle="--", color="black")
# plt.xlabel("Time ")
# plt.ylabel("Temperature difference [°C]")
# plt.title("T zones - T_target – "+ selected_day)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"Temp_diff.{letter}{n}.{selected_day}.png")
# plt.close()
    

# #Total HVAC power for one day 
# plt.figure(figsize=(10,5))
# plt.plot( res_day.index, res_day["TotalHVAC_Power"], color='green')
# plt.plot(res_dbaseline.index, res_dbaseline["TotalHVAC_Power"], label=f"baseline", linestyle="--")
# plt.xlabel("Time")
# plt.ylabel("Total HVAC Power [W]")
# plt.legend()
# plt.savefig(f"Powers_Agent{letter}{n}.{selected_day}.png")
# plt.close()