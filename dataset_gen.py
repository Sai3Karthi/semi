import numpy as np
import pandas as pd
import random

# ==========================================
# CONFIGURATION
# ==========================================
NUM_DEVICES = 500         # Number of unique SiC chips to simulate
BASE_MAX_CYCLES = 50000   # Average lifespan in cycles
MEASUREMENT_INTERVAL = 500 # Record sensor data every 500 cycles (to keep dataset size manageable but large)

data = []

print(f"Generating synthetic physics-backed data for {NUM_DEVICES} devices...")

for device_id in range(1, NUM_DEVICES + 1):
    # 1. Manufacturing Variance: Give each chip a unique lifespan (e.g., 40k to 60k cycles)
    max_cycles = int(np.random.normal(loc=BASE_MAX_CYCLES, scale=5000))
    
    # 2. Base baseline characteristics for a new chip
    base_rOn = np.random.normal(20.0, 0.5)     # 20 mOhms
    base_vdsOn = np.random.normal(1.5, 0.05)   # 1.5 Volts
    base_tJunction = np.random.normal(120.0, 2.0) # 120 C operating temp
    base_vth = np.random.normal(2.5, 0.1)      # 2.5 Volts
    base_swLoss = np.random.normal(1.2, 0.05)  # 1.2 mJ
    
    # Run the chip from cycle 0 until it dies
    for current_cycle in range(0, max_cycles, MEASUREMENT_INTERVAL):
        
        # Calculate how far along the chip's life we are (0.0 to 1.0)
        life_fraction = current_cycle / max_cycles
        
        # ----------------------------------------------------
        # PHYSICS MATH: Calculate Degradation (Linear + Exponential)
        # ----------------------------------------------------
        # Exponential runaway happens in the last 20% of life
        exp_factor = np.exp(5 * (life_fraction - 0.8)) if life_fraction > 0.8 else 0
        
        # R_on increases slowly, then spikes
        rOn = base_rOn + (life_fraction * 2.0) + (exp_factor * 8.0)
        
        # Vds_on follows R_on closely (V = I*R)
        vdsOn = base_vdsOn + (life_fraction * 0.2) + (exp_factor * 0.8)
        
        # Junction Temp spikes as R_on goes up (Thermal runaway)
        tJunction = base_tJunction + (life_fraction * 10.0) + (exp_factor * 40.0)
        
        # Vth shifts downward over time due to gate oxide trapping
        vth = base_vth - (life_fraction * 0.4) - (exp_factor * 0.2)
        
        # Switching losses increase as the device gets hotter
        swLoss = base_swLoss + (life_fraction * 0.3) + (exp_factor * 0.5)
        
        # ----------------------------------------------------
        # SENSOR NOISE: Add Gaussian noise to make it realistic
        # ----------------------------------------------------
        rOn += np.random.normal(0, rOn * 0.02)         # 2% noise
        vdsOn += np.random.normal(0, vdsOn * 0.015)    # 1.5% noise
        tJunction += np.random.normal(0, tJunction * 0.01) # 1% noise
        vth += np.random.normal(0, abs(vth) * 0.02)    # 2% noise
        swLoss += np.random.normal(0, swLoss * 0.025)  # 2.5% noise
        
        # ----------------------------------------------------
        # TARGETS
        # ----------------------------------------------------
        rul = max_cycles - current_cycle
        hi = max(0.0, (rul / max_cycles) * 100) # Health Index %
        
        # Append to dataset
        data.append({
            'device_id': device_id,
            'thermCycles': current_cycle,
            'tJunction': round(tJunction, 2),
            'vdsOn': round(vdsOn, 4),
            'rOn': round(rOn, 2),
            'vth': round(vth, 4),
            'swLoss': round(swLoss, 3),
            'HI': round(hi, 2),
            'RUL': rul
        })

# Create DataFrame and save
df = pd.DataFrame(data)
df.to_csv("sic_degradation_dataset.csv", index=False)

print(f"Dataset generated successfully! Shape: {df.shape}")
print(df.head())