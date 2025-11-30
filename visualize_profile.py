import numpy as np
import matplotlib.pyplot as plt
import pandapower.networks as pn

def generate_load_profiles(net, T: int, seed: int = 42):
    """
    Generate realistic load profiles with daily patterns and noise.
    
    Returns:
        load_P_profiles: dict mapping load_idx -> P timeseries
        load_Q_profiles: dict mapping load_idx -> Q timeseries
    """
    np.random.seed(seed)
    
    load_P_profiles = {}
    load_Q_profiles = {}
    
    for load_idx in range(len(net.load)):
        P_base = net.load.at[load_idx, "p_mw"]
        Q_base = net.load.at[load_idx, "q_mvar"]
        
        # Daily pattern (simplified)
        t_array = np.arange(T)
        daily_pattern = 0.8 + 0.2 * np.sin(2 * np.pi * t_array / (T * 0.5))
        
        # Add noise
        noise = np.random.normal(0, 0.02, T)
        
        P_profile = P_base * daily_pattern * (1 + noise)
        Q_profile = Q_base * daily_pattern * (1 + noise)
        
        load_P_profiles[load_idx] = P_profile
        load_Q_profiles[load_idx] = Q_profile
    
    print(f"[LOAD] Generated profiles for {len(net.load)} loads")
    return load_P_profiles, load_Q_profiles


def visualize_load_profiles(load_P_profiles, load_Q_profiles, T=1200):
    """Visualize load profiles with daily patterns and noise."""
    
    # Create time array (convert to minutes for better readability)
    time_minutes = np.arange(T) / 60  # Convert seconds to minutes
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # ===================================================================
    # Plot 1: Multiple Active Power (P) profiles
    # ===================================================================
    ax1 = axes[0]
    
    # Select 5 representative loads (different sizes)
    load_indices = [0, 10, 25, 50, 75]  # Sample different loads
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
    
    for idx, load_idx in enumerate(load_indices):
        if load_idx in load_P_profiles:
            profile = load_P_profiles[load_idx]
            ax1.plot(time_minutes, profile, 
                    label=f'Load {load_idx} ({profile.mean():.1f} MW avg)',
                    linewidth=1.5, alpha=0.8, color=colors[idx])
    
    ax1.set_xlabel('Time (minutes)', fontsize=12)
    ax1.set_ylabel('Active Power (MW)', fontsize=12)
    ax1.set_title('Active Power Load Profiles with Daily Pattern', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Add annotations
    ax1.annotate('Daily sinusoidal pattern\nwith random noise', 
                xy=(10, ax1.get_ylim()[1]*0.9),
                fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ===================================================================
    # Plot 2: Single load - detailed view showing pattern + noise
    # ===================================================================
    ax2 = axes[1]
    
    # Pick one load for detailed view
    detail_load = 25
    if detail_load in load_P_profiles:
        profile = load_P_profiles[detail_load]
        P_base = profile.mean()
        
        # Reconstruct the clean pattern (without noise)
        t_array = np.arange(T)
        clean_pattern = P_base * (0.8 + 0.2 * np.sin(2 * np.pi * t_array / (T * 0.5)))
        
        # Plot both
        ax2.plot(time_minutes, clean_pattern, 
                label='Base Daily Pattern (no noise)', 
                linewidth=2, color='#34495E', linestyle='--', alpha=0.7)
        ax2.plot(time_minutes, profile, 
                label='Actual Profile (with noise)', 
                linewidth=1, color='#E74C3C', alpha=0.8)
        
        # Highlight noise region
        ax2.fill_between(time_minutes, clean_pattern, profile, 
                        alpha=0.2, color='orange', label='Noise')
    
    ax2.set_xlabel('Time (minutes)', fontsize=12)
    ax2.set_ylabel('Active Power (MW)', fontsize=12)
    ax2.set_title(f'Detailed View: Load {detail_load} - Pattern vs Noise', 
                  fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # ===================================================================
    # Plot 3: Reactive Power (Q) profiles
    # ===================================================================
    ax3 = axes[2]
    
    for idx, load_idx in enumerate(load_indices):
        if load_idx in load_Q_profiles:
            profile = load_Q_profiles[load_idx]
            ax3.plot(time_minutes, profile, 
                    label=f'Load {load_idx} ({profile.mean():.1f} MVAr avg)',
                    linewidth=1.5, alpha=0.8, color=colors[idx])
    
    ax3.set_xlabel('Time (minutes)', fontsize=12)
    ax3.set_ylabel('Reactive Power (MVAr)', fontsize=12)
    ax3.set_title('Reactive Power Load Profiles', 
                  fontsize=14, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # ===================================================================
    # Add overall statistics box
    # ===================================================================
    total_P_avg = sum(p.mean() for p in load_P_profiles.values())
    total_Q_avg = sum(q.mean() for q in load_Q_profiles.values())
    
    stats_text = f"""
    Grid Statistics:
    • Total Loads: {len(load_P_profiles)}
    • Avg Total P: {total_P_avg:.1f} MW
    • Avg Total Q: {total_Q_avg:.1f} MVAr
    • Simulation Time: {T/60:.0f} min
    • Pattern: Daily sinusoid
    • Noise: σ = 2%
    """
    
    fig.text(0.02, 0.02, stats_text, fontsize=10, family='monospace',
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='lightyellow', 
                     alpha=0.9, edgecolor='black'))
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])  # Make room for stats box
    
    return fig


# ===================================================================
# Main execution
# ===================================================================
if __name__ == "__main__":
    print("Generating IEEE 118-bus system load profiles...")
    
    # Load IEEE 118-bus system
    net = pn.case118()
    
    # Generate load profiles (T=1200 seconds = 20 minutes)
    T = 1200
    load_P_profiles, load_Q_profiles = generate_load_profiles(net, T, seed=42)
    
    # Visualize
    print("Creating visualization...")
    fig = visualize_load_profiles(load_P_profiles, load_Q_profiles, T)
    
    # Save figure
    plt.savefig('load_profiles_visualization.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: load_profiles_visualization.png")
    
    plt.show()