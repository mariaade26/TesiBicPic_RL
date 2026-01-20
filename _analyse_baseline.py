import numpy as np
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


# Load simulation results
res = pd.read_csv("Default (baseline) dati/5zone_setpoint_default_elena.csv", index_col='Time')
start_datetime = pd.to_datetime("2023-01-01")
res["Datetime"] = [start_datetime + pd.Timedelta(seconds=int(sec)) for sec in res.index]
res.set_index("Datetime", inplace=True)

# Parameters (should match those used in simulation)
fmu_step_size = 15*60  # seconds

# Filter data for analysis
res_occ = res[(pd.to_datetime(res.index).hour >= 8) & (pd.to_datetime(res.index).hour <= 17)]
# selected_day = "2023-01-01"  # Change this variable to select a different day
# res_test = res[pd.to_datetime(res.index).date == pd.to_datetime(selected_day).date()]
selected_start_day = "2023-01-01"  # Start day
selected_end_day = "2023-03-31"    # End day (inclusive)
mask = (res.index.date >= pd.to_datetime(selected_start_day).date()) & (res.index.date <= pd.to_datetime(selected_end_day).date())
res_test = res[mask]
selected_day = f"{selected_start_day}_to_{selected_end_day}"
res_occ_test = res_test[(pd.to_datetime(res_test.index).hour >= 8) & (pd.to_datetime(res_test.index).hour <= 17)]

# Metrics year
# total_energy = res["TotalHVAC_Power"].sum() * (fmu_step_size/3600)/1000  # kWh
# num_days = (res.index[-1].date() - res.index[0].date()).days
# daily_energy = total_energy / num_days
# m_comfort_viol = (res_occ["Total_PPD"] > 15).sum()/num_days
# avg_ppd = res_occ["Total_PPD"].mean()
# metrics_file = "Default (baseline) dati/Metrics_baselineYear.csv"
# metrics_data = {
#     "total energy": total_energy,
#     "mean daily energy": daily_energy,
#     "comfort violations": m_comfort_viol,
#     "avg ppd": avg_ppd
# }
# Metrics test period
energy_test = res_test["TotalHVAC_Power"].sum() * (fmu_step_size/3600)/1000  # kWh
num_days = (res_test.index[-1].date() - res_test.index[0].date()).days+1
daily_energy_test = energy_test / num_days
#m_comfort_viol_test = (res_occ_test["Total_PPD"] > 15).sum()/num_days
T_target= [21 if 8 <= ts.hour < 18 else 15 for ts in res_test.index]
Temps = res_test[[f"Temp_{n}" for n in range(1, 6)]]
diff = Temps.subtract(T_target, axis=0).abs()
violations = (diff > 1).sum() #vettor with number of violations for each zone (5 values)
total_viol = violations.sum()
viol_prc = violations / len(res_test.index) *100 #percentage of time with violations for each zone
mean_viol= violations.mean() #mean number of violations accross zones
mean_viol_prc= mean_viol / len(res_test.index) *100 #mean percentage of time with violations accross zones
avg_ppd = res_occ_test["Total_PPD"].mean()


deviation_index = sum(abs(res_test[f'Temp_{i}'] - T_target) for i in range(1, 6))
mean_deviation = deviation_index.mean()


metrics_file_test = f"Default (baseline) dati/Metrics_baseline.csv"


#with open(metrics_file, "w") as f:
    # f.write("year total energy,mean daily energy,m_comfort_viol,avg_ppd\n")
    # f.write(f"{total_energy},{daily_energy},{m_comfort_viol},{avg_ppd}\n")
    # f.write("\n")

with open(metrics_file_test, "w") as f:
    f.write("total_energy,n_violations_1,n_violations_2,n_violations_3,n_violations_4,n_violations_5,violations_mean,total_viol,viol%_1,viol%_2,viol%_3,viol%_4,viol%_5,viol%_mean,mean_cumulative_deviation,avg_ppd_occupancy\n")
    f.write(f"{energy_test},{violations[0]},{violations[1]},{violations[2]},{violations[3]},{violations[4]},{mean_viol},{total_viol},{viol_prc[0]:.2f},{viol_prc[1]:.2f},{viol_prc[2]:.2f},{viol_prc[3]:.2f},{viol_prc[4]:.2f},{mean_viol_prc:.2f},{mean_deviation},{avg_ppd}\n")




#PLOTTING

# #Policy actions (setpoints) for one day 
# plt.figure(figsize=(10,5))
# for i in range(1, 6):
#     #plt.plot(res_test.index, res_test[f"CoolSetPoint_{i}"], label=f"CoolSetPoint_{i}", linestyle="--")
#     plt.plot(res_test.index, res_test[f"Temp_{i}"], label=f"Temp_{i}")
# plt.plot(res_test.index, res_test["HeatSetPoint_1"], label=f"HeatSetPoint")    
# plt.xlabel("Time")
# plt.ylabel("Heating setpoint [°C]")
# plt.title(f"Heating setpoints RB control- {selected_day} ")
# plt.legend()
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"Default (baseline) dati/TempVSSetPoint.png")
# plt.close()

# #Zone temperatures for one day 
# plt.figure(figsize=(10,5))
# for i in range(1, 6):
#     plt.plot(res_test.index, res_test[f"Temp_{i}"], label=f"Temp_{i}")
# plt.xlabel("Time ")
# plt.ylabel("Zone Temperature [°C]")
# plt.title(f"Zone temperatures –{selected_day} ")
# plt.legend()
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"ZoneTemps_default.png")
# plt.close()

# #Total HVAC power for one day 
# plt.figure(figsize=(10,5))
# plt.plot( res_test.index, res_test["TotalHVAC_Power"], label='Total HVAC power')
# plt.savefig(f"Default (baseline) dati/Powers_baseline.{selected_day}.png")
# plt.close()