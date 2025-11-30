"""
TTM-Based DoS Detection for Power Grid PMU Networks
FINAL VERSION: PACKET STATUS ONLY for maximum DoS detection
"""

import numpy as np
import pandas as pd
import random
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

import torch
import torch.nn as nn

print("✓ All imports successful")

# =============================================================================
# SIMPLE TTM MODEL
# =============================================================================
class SimpleTTM(nn.Module):
    """TimeMixer-inspired forecasting model for packet status only"""
    def __init__(self, context_length, prediction_length, num_channels, hidden_dim=64):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_channels = num_channels

        self.input_proj = nn.Linear(context_length, hidden_dim)

        self.channel_mix = nn.Sequential(
            nn.Linear(num_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_channels)
        )

        self.temporal_mix = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, prediction_length)
        )

    def forward(self, x):
        x_t = x.transpose(1, 2)
        x_proj = self.input_proj(x_t)
        x_mixed = x_proj.transpose(1, 2)
        x_mixed = self.channel_mix(x_mixed)
        x_mixed = x_mixed.transpose(1, 2)
        forecast = self.temporal_mix(x_mixed)
        forecast = forecast.transpose(1, 2)
        return forecast

print("✓ SimpleTTM model defined")

# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    T = 1200
    DT = 1.0
    SEED = 42

    PMU_SIGMA_VMAG_PU = 0.001
    PMU_SIGMA_VANG_DEG = 0.01
    N_PMU_TARGET = 70

    ATTACK_WINDOWS_CONFIG = [
        {"window": (80, 110), "policy": "random", "split": "train"},
        {"window": (140, 170), "policy": "burst", "split": "train"},
        {"window": (320, 350), "policy": "leader_targeted", "split": "train"},
        {"window": (380, 410), "policy": "hold", "split": "train"},
        {"window": (440, 470), "policy": "delay", "split": "train"},
        {"window": (560, 650), "policy": "multiphase_ddos", "split": "train"},
        {"window": (770, 800), "policy": "leader_targeted", "split": "test"},
        {"window": (830, 860), "policy": "hold", "split": "test"},
        {"window": (890, 980), "policy": "multiphase_ddos", "split": "test"},
        {"window": (1010, 1040), "policy": "delay", "split": "test"},
        {"window": (1070, 1100), "policy": "random", "split": "test"},
        {"window": (1130, 1160), "policy": "burst", "split": "test"},
    ]

    N_ATTACK_TARGETS = 10

    ATTACK_POLICIES = {
        "random": {"drop_p": 0.90},
        "burst": {"burst_p": 0.85, "burst_len": 10},
        "hold": {"drop_p": 0.92},
        "delay": {"drop_p": 0.88, "delay_len": 5},
        "multiphase_ddos": {
            "phases": [
                {"name": "infection", "duration": 20, "drop_p": 0.30},
                {"name": "confirmation", "duration": 10, "drop_p": 0.50},
                {"name": "flooding", "duration": 40, "drop_p": 0.95},
                {"name": "clearing", "duration": 15, "drop_p": 0.40}
            ]
        },
        "leader_targeted": {
            "target_leaders": True,
            "leader_drop_p": 0.95,
            "follower_drop_p": 0.50
        }
    }

    BG_DROP_PROB = 0.001

    TTM_CONTEXT_LENGTH = 64
    TTM_PREDICTION_LENGTH = 16
    TTM_NUM_EPOCHS = 20  # More epochs for packet-only training
    TTM_BATCH_SIZE = 16  # Smaller batch for stability
    TTM_LEARNING_RATE = 0.0005  # Lower LR for stability

    OUTPUT_DIR = Path("results_ttm_vs_ml")
    OUTPUT_DIR.mkdir(exist_ok=True)

config = Config()
np.random.seed(config.SEED)
random.seed(config.SEED)
torch.manual_seed(config.SEED)

# =============================================================================
# GRID SETUP
# =============================================================================
def setup_grid():
    net = pn.case118()
    pp.runpp(net, calculate_voltage_angles=True, numba=False)
    print(f"[GRID] IEEE 118-bus loaded: {len(net.bus)} buses, {len(net.line)} lines")
    return net

def select_pmus(net):
    gen_buses = set(int(b) for b in net.gen.bus.values) if len(net.gen) else set()
    G = top.create_nxgraph(net, respect_switches=True)
    degrees = dict(G.degree())
    sorted_buses = sorted(degrees.keys(), key=lambda b: degrees[b], reverse=True)

    pmu_buses = set(gen_buses)
    for bus in sorted_buses:
        if len(pmu_buses) >= config.N_PMU_TARGET:
            break
        pmu_buses.add(bus)

    return sorted(list(pmu_buses))

# =============================================================================
# DOS ATTACK INJECTION
# =============================================================================
def inject_dos_attack(packet_status, attack_targets, attack_window, policy, t):
    attack_start, attack_end = attack_window
    if not (attack_start <= t < attack_end):
        return

    policy_params = config.ATTACK_POLICIES[policy]

    if policy == "multiphase_ddos":
        phases = policy_params["phases"]
        time_in_attack = t - attack_start
        cumulative_duration = 0
        current_phase = None
        for phase in phases:
            if time_in_attack < cumulative_duration + phase["duration"]:
                current_phase = phase
                break
            cumulative_duration += phase["duration"]
        if current_phase is None:
            current_phase = phases[-1]
        drop_p = current_phase["drop_p"]
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"

    elif policy == "random":
        drop_p = policy_params["drop_p"]
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"

    elif policy in ["burst", "hold", "delay"]:
        drop_p = policy_params.get("drop_p", 0.85)
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped" if policy != "delay" else "delayed"

    elif policy == "leader_targeted":
        drop_p = 0.90
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"

# =============================================================================
# DATA GENERATION
# =============================================================================
def generate_raw_timeseries(net, pmu_buses):
    """Generate raw PMU time series with DoS attacks"""
    print(f"\n[DATA GEN] Generating packet status time series for {len(pmu_buses)} PMUs...")

    attack_targets_per_window = {}
    for attack_config in config.ATTACK_WINDOWS_CONFIG:
        attack_start, attack_end = attack_config["window"]
        policy = attack_config["policy"]
        split = attack_config["split"]
        targets = random.sample(pmu_buses, min(config.N_ATTACK_TARGETS, len(pmu_buses)))
        attack_targets_per_window[(attack_start, attack_end)] = {
            "targets": targets, "policy": policy, "split": split
        }

    time_series_data = {bus: {"V_mag": [], "V_ang": [], "status": []} for bus in pmu_buses}
    labels_per_timestep = []

    load_P_profiles = {}
    for load_idx in range(len(net.load)):
        P_base = net.load.at[load_idx, "p_mw"]
        t_array = np.arange(config.T)
        daily_pattern = 0.8 + 0.2 * np.sin(2 * np.pi * t_array / (config.T * 0.5))
        noise = np.random.normal(0, 0.02, config.T)
        load_P_profiles[load_idx] = P_base * daily_pattern * (1 + noise)

    for t in range(config.T):
        for load_idx in range(len(net.load)):
            net.load.at[load_idx, "p_mw"] = load_P_profiles[load_idx][t]

        try:
            pp.runpp(net, calculate_voltage_angles=True, numba=False)
            converged = True
        except:
            converged = False

        packet_status = {bus: "received" for bus in pmu_buses}

        for bus in pmu_buses:
            if random.random() < config.BG_DROP_PROB:
                packet_status[bus] = "dropped"

        for (attack_start, attack_end), attack_info in attack_targets_per_window.items():
            inject_dos_attack(
                packet_status, attack_info["targets"],
                (attack_start, attack_end), attack_info["policy"], t
            )

        is_attack = 0
        for (attack_start, attack_end) in attack_targets_per_window.keys():
            if attack_start <= t < attack_end:
                is_attack = 1
                break
        labels_per_timestep.append(is_attack)

        for bus in pmu_buses:
            if converged and packet_status[bus] == "received":
                V_mag = net.res_bus.at[bus, "vm_pu"] + np.random.normal(0, config.PMU_SIGMA_VMAG_PU)
                V_ang = net.res_bus.at[bus, "va_degree"] + np.random.normal(0, config.PMU_SIGMA_VANG_DEG)
            else:
                if len(time_series_data[bus]["V_mag"]) > 0:
                    V_mag = time_series_data[bus]["V_mag"][-1]
                    V_ang = time_series_data[bus]["V_ang"][-1]
                else:
                    V_mag = 1.0
                    V_ang = 0.0

            time_series_data[bus]["V_mag"].append(V_mag)
            time_series_data[bus]["V_ang"].append(V_ang)
            time_series_data[bus]["status"].append(1 if packet_status[bus] == "received" else 0)

        if (t + 1) % 200 == 0:
            print(f"  Progress: {t+1}/{config.T}")

    print(f"[DATA GEN] Complete. Attack ratio: {np.mean(labels_per_timestep):.1%}")
    return time_series_data, labels_per_timestep

# =============================================================================
# TTM DATA PREPARATION - PACKET STATUS ONLY
# =============================================================================
def prepare_ttm_dataset(time_series_data, labels, pmu_buses):
    """Convert to TTM format - PACKET STATUS ONLY"""
    print(f"\n[TTM PREP] Preparing dataset (PACKET STATUS ONLY)...")

    n_timesteps = len(labels)
    n_channels = len(pmu_buses)  # ONLY 70 channels

    data_array = np.zeros((n_timesteps, n_channels))

    for i, bus in enumerate(pmu_buses):
        data_array[:, i] = time_series_data[bus]["status"]  # ONLY packet status

    context_len = config.TTM_CONTEXT_LENGTH
    pred_len = config.TTM_PREDICTION_LENGTH

    sequences_X = []
    sequences_y = []
    sequence_labels = []
    sequence_times = []

    for t in range(0, n_timesteps - context_len - pred_len, pred_len // 2):
        X = data_array[t:t+context_len, :]
        y = data_array[t+context_len:t+context_len+pred_len, :]
        label = int(np.any(labels[t+context_len:t+context_len+pred_len]))

        sequences_X.append(X)
        sequences_y.append(y)
        sequence_labels.append(label)
        sequence_times.append(t)

    X = np.array(sequences_X)
    y = np.array(sequences_y)
    labels_arr = np.array(sequence_labels)
    times = np.array(sequence_times)

    print(f"  Created {len(X)} sequences")
    print(f"  Shape: X={X.shape}, y={y.shape}")
    print(f"  Channels: {n_channels} PMUs × 1 feature (packet_status)")
    print(f"  Attack sequences: {labels_arr.sum()} ({labels_arr.mean()*100:.1f}%)")

    return X, y, labels_arr, times

def split_train_test(X, y, labels, times):
    """Split based on time (60/40)"""
    split_idx = int(0.6 * len(X))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    labels_train, labels_test = labels[:split_idx], labels[split_idx:]
    times_train, times_test = times[:split_idx], times[split_idx:]

    print(f"\n[SPLIT]")
    print(f"  Train: {len(X_train)} sequences ({labels_train.sum()} attacks)")
    print(f"  Test:  {len(X_test)} sequences ({labels_test.sum()} attacks)")

    return X_train, X_test, y_train, y_test, labels_train, labels_test, times_train, times_test

# =============================================================================
# TTM MODEL TRAINING - NORMAL DATA ONLY
# =============================================================================
def train_ttm_model(X_train, y_train, labels_train):
    """Train SimpleTTM on NORMAL data only"""
    print(f"\n[TTM TRAIN] Training on NORMAL packet patterns only...")
    
    normal_mask = labels_train == 0
    X_train_normal = X_train[normal_mask]
    y_train_normal = y_train[normal_mask]
    
    print(f"  Using {len(X_train_normal)} normal sequences (excluded {(~normal_mask).sum()} attacks)")
    
    X_train_tensor = torch.FloatTensor(X_train_normal)
    y_train_tensor = torch.FloatTensor(y_train_normal)

    model = SimpleTTM(
        context_length=config.TTM_CONTEXT_LENGTH,
        prediction_length=config.TTM_PREDICTION_LENGTH,
        num_channels=X_train_normal.shape[2],
        hidden_dim=64
    )

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.TTM_LEARNING_RATE)
    criterion = nn.MSELoss()

    train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.TTM_BATCH_SIZE, shuffle=True
    )

    model.train()
    for epoch in range(config.TTM_NUM_EPOCHS):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1}/{config.TTM_NUM_EPOCHS}: Loss = {avg_loss:.6f}")

    print(f"[TTM TRAIN] Complete! Model knows only normal packet patterns")
    return model

# =============================================================================
# TTM INFERENCE & DETECTION
# =============================================================================
def detect_anomalies_ttm(model, X_test, y_test):
    """Compute packet status forecast errors"""
    print(f"\n[TTM DETECT] Computing packet status forecast errors...")

    model.eval()
    X_test_tensor = torch.FloatTensor(X_test)

    forecast_errors = []

    with torch.no_grad():
        for i in range(len(X_test)):
            X_sample = X_test_tensor[i:i+1]
            y_true = y_test[i]
            y_pred = model(X_sample).numpy()[0]

            mse = np.mean((y_pred - y_true) ** 2)
            forecast_errors.append(mse)

    forecast_errors = np.array(forecast_errors)
    
    print(f"  Forecast error range: [{forecast_errors.min():.6f}, {forecast_errors.max():.6f}]")
    print(f"  Spread: {forecast_errors.max() - forecast_errors.min():.6f}")
    
    return forecast_errors

# =============================================================================
# EVALUATION
# =============================================================================
def evaluate_ttm(forecast_errors, labels_test):
    """Evaluate TTM detection performance"""
    print(f"\n[EVAL] TTM Performance (Packet Status Only)")

    anomaly_scores = forecast_errors

    auroc = roc_auc_score(labels_test, anomaly_scores)
    auprc = average_precision_score(labels_test, anomaly_scores)

    thresholds = np.percentile(anomaly_scores, np.linspace(50, 99, 50))
    best_f1 = 0
    best_threshold = 0

    for thresh in thresholds:
        y_pred = (anomaly_scores > thresh).astype(int)
        f1 = f1_score(labels_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    y_pred = (anomaly_scores > best_threshold).astype(int)

    cm = confusion_matrix(labels_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"  AUROC:          {auroc:.4f}")
    print(f"  AUPRC:          {auprc:.4f}")
    print(f"  F1 Score:       {best_f1:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  False Alarms:   {false_alarm_rate:.1%}")
    print(f"  Threshold:      {best_threshold:.6f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={tn:5d}  FP={fp:5d}")
    print(f"    FN={fn:5d}  TP={tp:5d}")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "f1": best_f1,
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": false_alarm_rate,
        "threshold": best_threshold,
        "y_pred": y_pred,
        "anomaly_scores": anomaly_scores
    }

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*80)
    print("TTM vs ML: DoS Detection Comparison")
    print("FINAL VERSION: Packet Status Only")
    print("="*80)

    net = setup_grid()
    pmu_buses = select_pmus(net)

    time_series_data, labels_per_timestep = generate_raw_timeseries(net, pmu_buses)

    X, y, labels, times = prepare_ttm_dataset(time_series_data, labels_per_timestep, pmu_buses)
    X_train, X_test, y_train, y_test, labels_train, labels_test, _, _ = split_train_test(X, y, labels, times)

    ttm_model = train_ttm_model(X_train, y_train, labels_train)

    forecast_errors = detect_anomalies_ttm(ttm_model, X_test, y_test)
    
    # Diagnostic
    print(f"\n  Class Separation Analysis:")
    print(f"    Normal (label=0): mean error = {forecast_errors[labels_test==0].mean():.6f}")
    print(f"    Attack (label=1): mean error = {forecast_errors[labels_test==1].mean():.6f}")
    print(f"    Separation: {abs(forecast_errors[labels_test==1].mean() - forecast_errors[labels_test==0].mean()):.6f}")
    
    ttm_results = evaluate_ttm(forecast_errors, labels_test)

    results_df = pd.DataFrame({
        "time": range(len(labels_test)),
        "label": labels_test,
        "ttm_score": ttm_results["anomaly_scores"],
        "ttm_pred": ttm_results["y_pred"]
    })
    results_df.to_csv(config.OUTPUT_DIR / "ttm_results_final.csv", index=False)

    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"\nTTM Model (Packet Status Only):")
    print(f"  AUROC: {ttm_results['auroc']:.4f}")
    print(f"  F1:    {ttm_results['f1']:.4f}")
    
    if ttm_results['auroc'] > 0.85:
        print(f"\n✅ SUCCESS! AUROC > 0.85")
        print(f"   TTM can effectively detect DoS attacks via packet patterns")
    else:
        print(f"\n⚠️  AUROC < 0.85 - Model may need tuning")
        print(f"   Possible fixes: More epochs, different architecture")

    print(f"\n✓ Results saved to: {config.OUTPUT_DIR}/ttm_results_final.csv")

if __name__ == "__main__":
    main()