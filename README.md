This repository contains the code developed within the MSc thesis “Reinforcement Learning for Building Energy Management: Sensitivity to Data and Training Strategies”.
The objective of this work is to investigate how different RL training setups—particularly episode definition and training horizon—affect control performance when applied to a building HVAC energy system simulated via FMU.

# Methodology
The Soft Actor-Critic (SAC) algorithm is employed to control the HVAC system of a multi-zone office building simulated in EnergyPlus and wrapped within a Gym API. The agent acts on the temperature set points during the winter season to minimise energy use while maintaining a comfortable indoor temperature. \
Two training approaches are compared:\
In the first (called T1), the environment resets at the end of each episode, with the simulation restarting from the same initial date and weather conditions. \
In the second approach (T2), the reset is ignored, enabling the agent to experience temporal continuity and different outdoor and operating conditions across episodes.

Actions: Heating temperature setpoints \
Observations: indoor thermal states, weather-related variables, time features... \
Reward function: two reward functions were employed. R_0 just temperature-related term; R_1 temperature + energy-related term 

Results are saved in the drive folder
https://drive.google.com/drive/folders/13R1EdK7baGo8bfKmOVFCYQeDRYhy5xTK?usp=drive_link \
model_logs_01     -> reward function: R_0; training approach 1 \
model_logs_02     -> reward function: R_0; training approach 2 \
model_logs_11     -> reward function: R_1; training approach 1 \
model_logs_12     -> reward function: R_1; training approach 2 

Inside the model logs directories, results are saved with alpha-numeric names to identify the training configuration (number of episodes and episode's length) \
Example: a01_ where "a" identify the episode length, "0" identify the run, "1" identify the number of episodes.
See the file in the drive folder https://docs.google.com/spreadsheets/d/1jdfM8aA3t-N82af3P08wAFWLGuBIXf-sK47qFlqga6s/edit?usp=drive_link for clarity

# REPOSITORY CONTENTS:
## Data
f_5Zone_Control_SETPOINT.2021.fmu       used for training \
f_5Zone_Control_SETPOINT.2021.fmu       used for testing the control policy \
f_5Zone_Control_SETPOINT.2021.fmu       unused

## Default (baseline) 
Results  and metrics with RB control

## Training:
_train.1.py         # uses training approach T1: reset at the end of each episode \
_train.2.py         # uses training approach T2: the simulation runs progressively across the episodes (ignore reset flag)

## Deployment:
_test.py # tests the model on a fmu file different from the training one

## Post-processing
_analyse_metrics.py                        # loads results of the simulations and calculates metrics \
_analyse_baseline.py                       # loads the baseline values and calculates metrics \
_analyse_results_grafici.singleplots.py    # loads results of the simulations and plots graphs for selected days \
_grafici.allmetrics_training.py            # loads metrics and makes graphs for comparison

# Software Dependencies and Compatibility Notes
Ubuntu 20.04 \
EnergyPlus 9.06 (FMU exported from EnergyPlus)

Compatibility wrapper applied to solve issues between Gym (0.26) and FMI-MLC



