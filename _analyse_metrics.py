import numpy as np
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

fmu_step_size = 15*60  # seconds
# Load simulation results
train= "2" # it identifies the training approach
rew= "1"  # it identifies the reward function
run= "6" # <- it identifies the training run for each configuration
#letters=["a","b","c"] # <---  episodes length
letters=["A","B"] # <---  episodes length
for letter in letters:
    for i in range (1,5):
        if i == 1:
            n_episodes = 20
        elif i == 2:
            n_episodes = 50
        elif i == 3:
            n_episodes = 100
        else:
            n_episodes = 200
        
        res = pd.read_csv(f"./model_logs.{rew}{train}/{letter}{run}{i}_/Test_results.csv", index_col='Date', parse_dates=True)
        # Filter data for analysis
        res_occ = res[(res.index.hour >= 8) & (res.index.hour <= 17)]

    
        # Metrics
        total_energy = res["TotalHVAC_Power"].sum() * (fmu_step_size/3600)/1000  # kWh
        num_days = (res.index[-1].date() - res.index[0].date()).days
        daily_energy = total_energy / num_days
        #mean_comfort_viol = (res_occ["Total_PPD"] > 15).sum()/num_days
        T_target= [21 if 8 <= ts.hour < 18 else 15 for ts in res.index]
        Temps = res[[f"Temp_{n}" for n in range(1, 6)]]
        diff = Temps.subtract(T_target, axis=0).abs()
        violations = (diff > 1).sum() #vettor with number of violations for each zone (5 values)
        viol_prc = violations / len(res.index) *100 #percentage of time with violations for each zone
        total_viol = violations.sum()
        mean_viol= violations.mean() #mean number of violations accross zones
        mean_viol_prc= mean_viol / len(res.index) *100 #mean percentage of time with violations accross zones
        avg_ppd = res_occ["Total_PPD"].mean()

        deviation_index = sum(abs(res[f'Temp_{i}'] - T_target) for i in range(1, 6))
        mean_deviation = deviation_index.mean()

        deviation_index_1=abs(res['Temp_1'] - T_target)
        mean_dev_1= deviation_index_1.mean()
        deviation_index_2=abs(res['Temp_2'] - T_target)
        mean_dev_2= deviation_index_2.mean()
        deviation_index_3=abs(res['Temp_3'] - T_target)
        mean_dev_3= deviation_index_3.mean()
        deviation_index_4=abs(res['Temp_4'] - T_target)
        mean_dev_4= deviation_index_4.mean()
        deviation_index_5=abs(res['Temp_5'] - T_target)
        mean_dev_5= deviation_index_5.mean()

        metrics_file = f"Metrics{rew}{train}/Metrics.{train}.{run}.csv"
        metrics_dir = os.path.dirname(metrics_file)
        if not os.path.exists(metrics_dir):
            os.makedirs(metrics_dir)
        
        write_header = not os.path.isfile(metrics_file)
        with open(metrics_file, "a") as f:
            if write_header:
                f.write("sim name,ep_legth,n_ep,total_energy,n_violations_1,n_violations_2,n_violations_3,n_violations_4,n_violations_5,total_viol,violations_mean,viol%_1,viol%_2,viol%_3,viol%_4,viol%_5,viol%_mean,mean_dev_1,mean_dev_2,mean_dev_3,mean_dev_4,mean_dev_5,mean_cumulative_deviation,avg_ppd_occupancy\n")
            f.write(f"{letter}.{i},{letter},{n_episodes},{total_energy},{violations[0]},{violations[1]},{violations[2]},{violations[3]},{violations[4]},{total_viol},{mean_viol},{viol_prc[0]:.2f},{viol_prc[1]:.2f},{viol_prc[2]:.2f},{viol_prc[3]:.2f},{viol_prc[4]:.2f},{mean_viol_prc:.2f},{mean_dev_1},{mean_dev_2},{mean_dev_3},{mean_dev_4},{mean_dev_5},{mean_deviation},{avg_ppd}\n")
        
