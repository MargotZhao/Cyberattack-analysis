import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# CONFIG (same as your definition)
# -----------------------------------------------------------
attack_start = 890
attack_end   = 980

phases = [
    ("infection",      20, "#FFF6D5"),  # light yellow
    ("confirmation",   10, "#FDE2A3"),  # darker yellow
    ("flooding",       40, "#F8C9C9"),  # red
    ("clearing",       15, "#CFE2FF"),  # blue
]

# -----------------------------------------------------------
# REQUIRED INPUTS from your pipeline:
#  forecast_errors : np.array of anomaly scores for test sequences
#  labels_test     : array of true attack labels (0/1)
#  threshold       : chosen threshold from evaluation step
#
#  times_test: starting time of each test window (from prepare function)
# -----------------------------------------------------------

def visualize_multiphase_ddos(times_test, forecast_errors, threshold, title="TTM Detection of Multi-Phase DDoS"):
    """
    times_test : array of starting time indices for each X_test sequence
    forecast_errors : anomaly scores from TTM
    threshold : chosen threshold for alert
    """

    # Convert window-based sequence times → continuous curve aligned to attack timeline
    time_axis = times_test
    score_axis = forecast_errors

    # Find first time where score crosses threshold
    detect_idx = np.where(score_axis > threshold)[0]
    detect_time = time_axis[detect_idx[0]] if len(detect_idx) > 0 else None

    # -----------------------------------------------------------
    # PLOT
    # -----------------------------------------------------------
    plt.figure(figsize=(14, 5))
    plt.plot(time_axis, score_axis, label="TTM anomaly score", color="blue", linewidth=2)

    # ---- Threshold line ----
    plt.axhline(threshold, color="green", linestyle="--", linewidth=2, label="TTM threshold")

    # ---- Attack shaded regions (phases) ----
    phase_start = attack_start
    for name, duration, color in phases:
        phase_end = phase_start + duration
        plt.axvspan(phase_start, phase_end, color=color, alpha=0.35, label=name if phase_start == attack_start else None)
        phase_start = phase_end

    # Entire attack window background (light blue)
    plt.axvspan(attack_start, attack_end, color="#D6E8FF", alpha=0.15, label="Attack Window")

    # ---- Detection vertical line ----
    if detect_time is not None:
        plt.axvline(detect_time, color="green", linewidth=3, label="TTM detect")

    # -----------------------------------------------------------
    plt.xlabel("Time step")
    plt.ylabel("Anomaly Score (MSE)")
    plt.title("Multi-Phase DDoS Attack Detection using TTM")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------
# HOW TO CALL IT  (example)
# -----------------------------------------------------------
visualize_multiphase_ddos(times_test, forecast_errors, threshold)
