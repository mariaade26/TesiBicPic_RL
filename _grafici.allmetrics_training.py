import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob

rew= "1" # it identifies the reward function
metric= "mean_cumulative_deviation"
# --------Metrics T2 grouped by ep_legth and n_ep-----------
metric_files_T2 = glob.glob(f"Metrics{rew}2/Metrics.*.csv") 
all_metrics_T2 = []

for fname in metric_files_T2:
    res_metrics = pd.read_csv(fname)
    res_metrics = res_metrics[~res_metrics["ep_legth"].str.lower().eq("c")]
    ep_lenth_list = []
    timesteps_list = []
    for _, row in res_metrics.iterrows():
        if row["ep_legth"] == "a" or row["ep_legth"] == "A":
            ep = "2 days"
            tmsteps= (24*60*60*2)/(15*60)*row["n_ep"]
        elif row["ep_legth"] == "b" or row["ep_legth"] == "B":
            ep = "1 month"
            tmsteps= (24*60*60*31)/(15*60)*row["n_ep"]
    #   elif row["ep_legth"] == "c" or row["ep_legth"] == "C":
            #ep = "3 months"
        timesteps_list.append(tmsteps)    
        ep_lenth_list.append(ep)
    res_metrics["ep_legth"] = ep_lenth_list
    res_metrics["timesteps"] = timesteps_list
    res_metrics["file"] = fname
    all_metrics_T2.append(res_metrics)

all_df_T2 = pd.concat(all_metrics_T2, ignore_index=True)
mean_std_T2 = all_df_T2.groupby(["ep_legth", "n_ep"])[metric].agg(['mean', 'std']).reset_index()
df_timesteps_T2= all_df_T2.groupby(["ep_legth", "timesteps"])[metric].agg(['mean', 'std']).reset_index()

# --------Metrics T1 grouped by ep_legth and n_ep-----------
metric_files_T1 = glob.glob(f"Metrics{rew}1/Metrics.*.csv")
all_metrics_T1 = []

for fname in metric_files_T1:
    res_metrics = pd.read_csv(fname)
    ep_lenth_list = []
    timesteps_list = []
    for _, row in res_metrics.iterrows():
        if row["ep_legth"] == "a" or row["ep_legth"] == "A":
            ep = "2 days"
            tmsteps= (24*60*60*2)/(15*60)*row["n_ep"]
        elif row["ep_legth"] == "b" or row["ep_legth"] == "B":
            ep = "1 month"
            tmsteps= (24*60*60*31)/(15*60)*row["n_ep"]
        elif row["ep_legth"] == "c" or row["ep_legth"] == "C":
            ep = "3 months"
            if row["n_ep"]!=200:
                tmsteps= (24*60*60*90)/(15*60)*row["n_ep"]
        timesteps_list.append(tmsteps)    
        ep_lenth_list.append(ep)
    res_metrics["ep_legth"] = ep_lenth_list
    res_metrics["timesteps"] = timesteps_list
    res_metrics["file"] = fname
    all_metrics_T1.append(res_metrics)

all_df_T1 = pd.concat(all_metrics_T1, ignore_index=True)
mean_std_T1 = all_df_T1.groupby(["ep_legth", "n_ep"])[metric].agg(['mean', 'std']).reset_index()
df_timesteps_T1= all_df_T1.groupby(["ep_legth", "timesteps"])[metric].agg(['mean', 'std']).reset_index()

#-----baseline-----------
res_baseline= pd.read_csv(f"Default (baseline) dati/Metrics_baseline.csv")
baseline_value = res_baseline[metric].iloc[0]

#--- Create subplots ---
font_size = 30  # set your desired font size
plt.rcParams.update({'font.size': font_size})
fig, axes = plt.subplots(1, 2, figsize=(30, 13.5), sharey=True)
pltxicks = sorted(res_metrics['n_ep'].unique())
#pltxicks = sorted(res_metrics['timesteps'].unique())

# --- T1 subplot ---
for ep_len in mean_std_T1["ep_legth"].unique():
    df = mean_std_T1[mean_std_T1["ep_legth"] == ep_len]
    #df = df_timesteps_T1[df_timesteps_T1["ep_legth"] == ep_len]
    axes[0].plot(df["n_ep"], df["mean"], marker='o', label=f"ep length={ep_len}", linewidth=3, markersize=14, markeredgewidth=1.5)
    #axes[0].plot(df["timesteps"], df["mean"], marker='o', label=f"T1 {ep_len}")
    axes[0].fill_between(df["n_ep"],
    #axes[0].fill_between(df["timesteps"],
                         df["mean"] - df["std"].fillna(0),
                         df["mean"] + df["std"].fillna(0),
                         alpha=0.2)

axes[0].plot(res_metrics['n_ep'], baseline_value * np.ones(len(res_metrics['n_ep'])), label="baseline", color="black", linestyle=":")
axes[0].set_xticks(pltxicks)
axes[0].set_title("Training approach T1")
axes[0].set_xlabel("Number of episodes")
#axes[0].set_xlabel("Total timesteps")
axes[0].set_ylabel("Sum of absolute temperature deviations [°C]")
#axes[0].set_ylabel("Energy [kWh]")
#axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, -0.18), ncol=4)
axes[0].grid(alpha=0.3)


#--- T2 subplot ---
for ep_len in mean_std_T2["ep_legth"].unique():
    df = mean_std_T2[mean_std_T2["ep_legth"] == ep_len]
    #df = df_timesteps_T2[df_timesteps_T2["ep_legth"] == ep_len]
    axes[1].plot(df["n_ep"], df["mean"], marker='o', label=f"ep length={ep_len}", linewidth=3, markersize=14, markeredgewidth=1.5)
    #axes[1].plot(df["timesteps"], df["mean"], marker='o', label=f"T2 {ep_len}")
    axes[1].fill_between(df["n_ep"],
    #axes[1].fill_between(df["timesteps"],
                         df["mean"] - df["std"].fillna(0),
                         df["mean"] + df["std"].fillna(0),
                         alpha=0.2)

axes[1].plot(res_metrics['n_ep'], baseline_value * np.ones(len(res_metrics['n_ep'])), label="baseline", color="black", linestyle=":")
axes[1].set_xticks(pltxicks)
axes[1].set_title("Training approach T2")
axes[1].set_xlabel("Number of episodes")
#axes[1].set_xlabel("Total timesteps")
#axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"Mean_Cumul_dev{rew}_T1_T2_.png")
#plt.savefig(f"TotEnergy{rew}_T1_T2_.png")
plt.close()

# # --- Single figure  ---
# font_size = 14  # set your desired font size
# plt.rcParams.update({'font.size': font_size})
# color_map = {"2 days": "tab:orange", "1 month": "tab:blue", "3 months": "tab:green"}
# plt.figure(figsize=(11, 6))
# # determine combined x range from available timesteps
# #x_vals = sorted(res_metrics['timesteps'].unique())

# for ep_len in ["1 month", "3 months"]:
#     color = color_map.get(ep_len, "black")
#     df = df_timesteps_T1[df_timesteps_T1["ep_legth"] == ep_len]
#     plt.plot(df["timesteps"], df["mean"], marker='o', label=f"ep length={ep_len}", color=color)
#     # plt.fill_between(df["timesteps"],
#     #                  df["mean"] - df["std"].fillna(0),
#     #                  df["mean"] + df["std"].fillna(0),
#     #                  alpha=0.2)

# #plt.plot(x_vals, baseline_value * np.ones(len(x_vals)), label="baseline", color="black", linestyle=":")

# plt.xlabel("Total timesteps")
# plt.ylabel("Number of temperature violations")
# plt.title("T1: Total number of temperature violations")
# plt.legend()
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.savefig(f"NumbViolTmsteps{rew}_T1.png")
# plt.close()

