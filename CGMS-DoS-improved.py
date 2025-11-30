# =============================================================================
# ENHANCED DoS Attack Detection for IEEE 118-Bus Power Grid
# Multi-Layer Cyber-Physical Feature-Based Detection with Advanced Techniques
# 
# NEW FEATURES:
# - Multi-phase DDoS modeling (infection → flooding → clearing)
# - Leader-follower PMU identification and targeted attacks
# - Frequency deviation and rotor angle dynamics features
# - Network-level communication metrics (latency, jitter, throughput)
# - Hybrid cyber-physical attack scenarios
# - Detection latency and response time metrics
# - Optional LSTM-based sequence modeling
# - IMPROVED: Fixed visualization functions with comprehensive topology views
# =============================================================================

import numpy as np
import pandas as pd
import random
import warnings
from collections import deque, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top
import pandapower.plotting as ppplot

from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, confusion_matrix,
    precision_score, recall_score, classification_report
)

import networkx as nx
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings('ignore')

# --- compat shim for generic bus coordinates across pandapower versions ---
try:
    # many versions expose it here
    from pandapower.plotting import create_generic_coordinates as _pp_create_coords
except Exception:
    _pp_create_coords = None

def ensure_generic_coords(net):
    """Ensure net.bus_geodata exists: use pandapower helper if available, else fallback."""
    if _pp_create_coords is not None:
        try:
            _pp_create_coords(net)  # idempotent: only fills if missing
            return
        except Exception:
            pass
    # Fallback: make coords via networkx layout
    G = top.create_nxgraph(net, respect_switches=True)
    pos = nx.kamada_kawai_layout(G)
    net.bus_geodata = pd.DataFrame({
        "x": [pos[i][0] for i in range(len(net.bus))],
        "y": [pos[i][1] for i in range(len(net.bus))]
    })


# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    """Global configuration parameters."""
    
    # Simulation time
    T = 1200                       # Total timesteps (20 minutes at 1 Hz) - CHANGED from 600
    DT = 1.0                       # Time step (seconds)
    SEED = 42
    
    # PMU settings
    PMU_SIGMA_VMAG_PU = 0.001      # Voltage magnitude noise (0.1%)
    PMU_SIGMA_VANG_DEG = 0.01      # Voltage angle noise (degrees)
    N_PMU_TARGET = 70              # Target number of PMUs
    
    # DoS attack configuration - REDESIGNED for proper coverage
    ATTACK_WINDOWS_CONFIG = [
        # TRAINING SET 
        {"window": (80, 110), "policy": "random", "split": "train"},                    # 30s
        {"window": (140, 170), "policy": "burst", "split": "train"},                    # 30s 
        {"window": (320, 350), "policy": "leader_targeted", "split": "train"},          # 30s
        {"window": (380, 410), "policy": "hold", "split": "train"},                     # 30s
        {"window": (440, 470), "policy": "delay", "split": "train"},                    # 30s
        {"window": (560, 650), "policy": "multiphase_ddos", "split": "train"},          # 90s - FULL CYCLE
        
        # TEST SET 
        {"window": (770, 800), "policy": "leader_targeted", "split": "test"},           # 30s
        {"window": (830, 860), "policy": "hold", "split": "test"},                      # 30s
        {"window": (890, 980), "policy": "multiphase_ddos", "split": "test"},           # 90s - FULL CYCLE
        {"window": (1010, 1040), "policy": "delay", "split": "test"},                   # 30s
        {"window": (1070, 1100), "policy": "random", "split": "test"},                  # 30s
        {"window": (1130, 1160), "policy": "burst", "split": "test"},                   # 30s
    ]
    
    N_ATTACK_TARGETS = 10          # Number of PMUs to attack
    
    # ENHANCED: Multi-phase DDoS attack modeling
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
    
    HYBRID_ATTACKS_ENABLED = True
    HYBRID_ATTACK_CONFIG = {
        "cyber_window": (250, 300),
        "physical_fault": {"line_idx": 42, "start_offset": 25, "duration": 20}
    }
    
    # Background benign glitches
    BG_DROP_PROB = 0.001            # 0.1% benign packet loss
    
    # Feature window settings
    WINDOW_SIZE = 20               # Window size in timesteps
    STEP_SIZE = 5                  # Stride for sliding window
    MIN_POS_IN_WINDOW = 10          # Label threshold
    
    # Kalman filter parameters
    KF_Q_VMAG = 1e-6               # Process noise (voltage magnitude)
    KF_Q_VANG = 5e-6               # Process noise (voltage angle)
    KF_R_VMAG = 1e-4               # Measurement noise (voltage magnitude)
    KF_R_VANG = 1e-3               # Measurement noise (voltage angle)
    KF_P0 = 1e-3                   # Initial covariance
    
    # Detection thresholds
    IFOREST_CONTAMINATION = 0.05
    
    # NEW: Model selection
    USE_LSTM = False               # Set to True to use LSTM model
    
    # Output
    OUTPUT_DIR = Path("results_118bus_enhanced")
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Visualization settings
    VIZ_DIR = OUTPUT_DIR / "visualizations"
    VIZ_DIR.mkdir(exist_ok=True)
    FIGSIZE_LARGE = (16, 12)
    FIGSIZE_MEDIUM = (14, 10)
    DPI = 150
    
    COLORS = {
        'normal_bus': '#B0B0B0',
        'pmu_follower': '#4A90E2',
        'pmu_leader': '#E74C3C',
        'critical_outline': '#FF0000',
        'articulation': '#FF6B6B',
        'bridge': '#FFA500',
        'peripheral': '#9B59B6',
        'line': '#888888',
        'community_palette': 'tab20'
    }
    
    SIZE = {
        'normal_bus': 30,
        'pmu_follower': 80,
        'pmu_leader': 140,
        'critical_bus': 100,
        'line_width': 0.8,
        'critical_line_width': 2.5
    }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


def hline(msg: str = ""):
    """Print a horizontal line with optional message."""
    print("=" * 80)
    if msg:
        print(msg)
        print("-" * 80)

def ensure_int_list(lst):
    """Convert list elements to native Python int."""
    return [int(x) for x in lst]

# =============================================================================
# GRID SETUP & PMU PLACEMENT
# =============================================================================
def setup_ieee118_grid():
    """
    Load IEEE 118-bus system and perform initial power flow.
    
    Returns:
        net: pandapower network
        slack_bus: slack bus index
        pv_buses: list of PV bus indices
        pq_buses: list of PQ bus indices
    """
    net = pn.case118()
    
    # Initial power flow
    pp.runpp(net, calculate_voltage_angles=True, numba=False)
    
    # Identify bus types
    NB = net.bus.shape[0]
    slack_bus = int(net.ext_grid.bus.iloc[0]) if len(net.ext_grid) else 0
    pv_buses = sorted({int(b) for b in net.gen.bus.values}) if len(net.gen) else []
    pq_buses = sorted(set(range(NB)) - {slack_bus} - set(pv_buses))
    
    print(f"[GRID] IEEE 118-bus system loaded")
    print(f"  Buses: {NB} | Lines: {len(net.line)} | Generators: {len(net.gen)} | Loads: {len(net.load)}")
    print(f"  Slack: {slack_bus} | PV: {len(pv_buses)} | PQ: {len(pq_buses)}")
    
    return net, slack_bus, pv_buses, pq_buses


def select_pmu_buses(net, n_target: int = 70, strategy: str = "hybrid"):
    """
    Select PMU placement locations.
    
    Strategy options:
    - 'generator': All generator buses
    - 'high_degree': High-degree buses (hubs)
    - 'hybrid': Generators + high-degree + some PQ buses
    
    Returns:
        pmu_buses: sorted list of PMU bus indices
    """
    NB = net.bus.shape[0]
    
    # Always include all generator buses
    gen_buses = set(int(b) for b in net.gen.bus.values) if len(net.gen) else set()
    
    if strategy == "generator":
        pmu_buses = sorted(gen_buses)
    
    elif strategy == "high_degree":
        # Build graph and get degree
        G = top.create_nxgraph(net, respect_switches=True)
        degrees = dict(G.degree())
        
        # Sort by degree
        sorted_buses = sorted(degrees.keys(), key=lambda b: degrees[b], reverse=True)
        pmu_buses = sorted(sorted_buses[:n_target])
    
    elif strategy == "hybrid":
        # Start with generators
        pmu_buses = set(gen_buses)
        
        # Add high-degree buses
        G = top.create_nxgraph(net, respect_switches=True)
        degrees = dict(G.degree())
        sorted_by_degree = sorted(degrees.keys(), key=lambda b: degrees[b], reverse=True)
        
        # Add until we reach target
        for bus in sorted_by_degree:
            if len(pmu_buses) >= n_target:
                break
            pmu_buses.add(bus)
        
        pmu_buses = sorted(pmu_buses)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    print(f"[PMU] Selected {len(pmu_buses)} PMU locations (strategy={strategy})")
    return ensure_int_list(pmu_buses)

def create_impedance_weighted_graph(net):
    """
    Create NetworkX graph with impedance-based edge weights.
    Low impedance = electrically close = low weight.
    
    Returns:
        G: NetworkX graph with 'weight' attribute on edges
    """
    G = top.create_nxgraph(net, respect_switches=True)
    
    # Add impedance weights to edges
    for idx, line in net.line.iterrows():
        from_bus = int(line['from_bus'])
        to_bus = int(line['to_bus'])
        
        # Calculate impedance magnitude from r_pu and x_pu
        r = line['r_ohm_per_km'] * line['length_km'] / net.bus.at[from_bus, 'vn_kv']**2 * net.sn_mva
        x = line['x_ohm_per_km'] * line['length_km'] / net.bus.at[from_bus, 'vn_kv']**2 * net.sn_mva
        impedance = np.sqrt(r**2 + x**2)
        
        # Assign as edge weight (some edges might not exist if line is out of service)
        if G.has_edge(from_bus, to_bus):
            G[from_bus][to_bus]['weight'] = impedance
    
    print(f"[IMPEDANCE GRAPH] Created weighted graph with {G.number_of_edges()} weighted edges")
    return G

def calculate_centrality_metrics(net):
    """
    Calculate three centrality metrics for every bus:
    1. Degree - simple connectivity count
    2. Closeness (topological) - unweighted graph distance
    3. Closeness (electrical) - impedance-weighted distance
    
    Returns:
        DataFrame with columns: [bus, degree, closeness_topo, closeness_electrical, betweenness]
    """
    # Create both graphs
    G_topo = top.create_nxgraph(net, respect_switches=True)
    G_weighted = create_impedance_weighted_graph(net)
    
    # Degree (simple)
    degree_dict = dict(G_topo.degree())
    
    # Closeness - topological (unweighted)
    closeness_topo = nx.closeness_centrality(G_topo)
    
    # Closeness - electrical (weighted by impedance)
    closeness_electrical = nx.closeness_centrality(G_weighted, distance='weight')
    
    # Betweenness (for later use)
    betweenness = nx.betweenness_centrality(G_weighted, weight='weight')
    
    # Create DataFrame
    metrics_df = pd.DataFrame({
        'bus': list(G_topo.nodes()),
        'degree': [degree_dict[bus] for bus in G_topo.nodes()],
        'closeness_topo': [closeness_topo[bus] for bus in G_topo.nodes()],
        'closeness_electrical': [closeness_electrical[bus] for bus in G_topo.nodes()],
        'betweenness': [betweenness[bus] for bus in G_topo.nodes()]
    })
    
    print(f"[CENTRALITY] Calculated metrics for {len(metrics_df)} buses")
    print(f"  Degree range: {metrics_df['degree'].min()}-{metrics_df['degree'].max()}")
    print(f"  Closeness (topo) range: {metrics_df['closeness_topo'].min():.3f}-{metrics_df['closeness_topo'].max():.3f}")
    print(f"  Closeness (elec) range: {metrics_df['closeness_electrical'].min():.3f}-{metrics_df['closeness_electrical'].max():.3f}")
    
    return metrics_df

# NEW: Leader PMU identification
def identify_leader_pmus(net, pmu_buses):
    """
    Identify critical 'leader' PMUs based on:
    - Generator buses (control critical points)
    - High betweenness centrality (critical communication paths)
    
    Returns:
        leader_pmus: list of leader PMU bus indices
        follower_pmus: list of follower PMU bus indices
    """
    G = top.create_nxgraph(net, respect_switches=True)
    betweenness = nx.betweenness_centrality(G)
    
    gen_buses = set(int(b) for b in net.gen.bus.values) if len(net.gen) else set()
    
    leaders = []
    followers = []
    
    betweenness_threshold = np.percentile(list(betweenness.values()), 80)
    
    for bus in pmu_buses:
        is_gen = bus in gen_buses
        high_centrality = betweenness.get(bus, 0) > betweenness_threshold
        
        if is_gen or high_centrality:
            leaders.append(bus)
        else:
            followers.append(bus)
    
    print(f"[PMU ROLES] Leaders: {len(leaders)} | Followers: {len(followers)}")
    return ensure_int_list(leaders), ensure_int_list(followers)


def identify_communities(net, centrality_metrics):
    """
    ENHANCED: Identify electrical communities using impedance-weighted Louvain
    with closeness-based refinement.
    
    Args:
        net: pandapower network
        centrality_metrics: DataFrame from calculate_centrality_metrics()
    
    Returns:
        communities: dict mapping community_id -> list of bus indices
        bus_to_community: dict mapping bus_idx -> community_id
        community_centers: dict mapping community_id -> center_bus_id
    """
    print(f"\n[COMMUNITY ENHANCED] Starting impedance-weighted detection...")
    
    # Step 1: Identify peripheral buses (25th percentile of degree)
    degree_threshold = centrality_metrics['degree'].quantile(0.25)
    peripheral_buses = set(centrality_metrics[centrality_metrics['degree'] <= degree_threshold]['bus'].values)
    normal_buses = set(centrality_metrics[centrality_metrics['degree'] > degree_threshold]['bus'].values)
    
    print(f"  Degree threshold (25th percentile): {degree_threshold:.1f}")
    print(f"  Peripheral buses: {len(peripheral_buses)}")
    print(f"  Normal buses: {len(normal_buses)}")
    
    # Step 2: Create impedance-weighted graph (exclude peripherals initially)
    G_full = create_impedance_weighted_graph(net)
    G_core = G_full.subgraph(normal_buses).copy()
    
    # Step 3: Run impedance-weighted Louvain on core buses
    from networkx.algorithms import community as nx_comm
    communities_sets = nx_comm.louvain_communities(G_core, weight='weight', seed=42)
    
    # Initial assignment
    communities = {}
    bus_to_community = {}
    
    for comm_id, comm_set in enumerate(communities_sets):
        communities[comm_id] = sorted(list(comm_set))
        for bus in comm_set:
            bus_to_community[bus] = comm_id
    
    print(f"  Initial communities (core only): {len(communities)}")
    
    # Step 4: Identify community centers using electrical closeness
    community_centers = {}
    for comm_id, buses in communities.items():
        # Find bus with highest electrical closeness within this community
        comm_closeness = centrality_metrics[centrality_metrics['bus'].isin(buses)]
        center_bus = int(comm_closeness.loc[comm_closeness['closeness_electrical'].idxmax(), 'bus'])
        community_centers[comm_id] = center_bus
    
    print(f"  Community centers identified: {len(community_centers)}")
    
    # Step 5: Refine boundary buses
    refined_count = 0
    for bus in normal_buses:
        # Get neighbors in different communities
        neighbors = list(G_full.neighbors(bus))
        neighbor_communities = set(bus_to_community.get(n) for n in neighbors if n in bus_to_community)
        
        if len(neighbor_communities) > 1:  # Boundary bus
            # Calculate impedance-weighted distance to each community center
            current_comm = bus_to_community[bus]
            current_center = community_centers[current_comm]
            
            min_distance = float('inf')
            best_comm = current_comm
            
            for comm_id, center in community_centers.items():
                try:
                    path_length = nx.shortest_path_length(G_full, bus, center, weight='weight')
                    if path_length < min_distance:
                        min_distance = path_length
                        best_comm = comm_id
                except nx.NetworkXNoPath:
                    continue
            
            # Reassign if closer to different community
            if best_comm != current_comm:
                communities[current_comm].remove(bus)
                communities[best_comm].append(bus)
                bus_to_community[bus] = best_comm
                refined_count += 1
    
    print(f"  Boundary buses refined: {refined_count}")
    
    # Step 6: Assign peripheral buses to nearest community
    for bus in peripheral_buses:
        # Find neighbors and their communities
        neighbors = [n for n in G_full.neighbors(bus) if n in bus_to_community]
        
        if neighbors:
            # Calculate distance to each neighbor's community center
            min_distance = float('inf')
            best_comm = None
            
            for neighbor in neighbors:
                neighbor_comm = bus_to_community[neighbor]
                center = community_centers[neighbor_comm]
                
                try:
                    path_length = nx.shortest_path_length(G_full, bus, center, weight='weight')
                    if path_length < min_distance:
                        min_distance = path_length
                        best_comm = neighbor_comm
                except nx.NetworkXNoPath:
                    continue
            
            if best_comm is not None:
                communities[best_comm].append(bus)
                bus_to_community[bus] = best_comm
        else:
            # Isolated bus - assign to community 0
            communities[0].append(bus)
            bus_to_community[bus] = 0
    
    print(f"  Peripheral buses assigned: {len(peripheral_buses)}")
    
    # Step 7: Sort each community's bus list
    for comm_id in communities:
        communities[comm_id] = sorted(communities[comm_id])
    
    print(f"\n[COMMUNITY ENHANCED] Final result: {len(communities)} communities")
    for comm_id, buses in communities.items():
        center = community_centers.get(comm_id, 'N/A')
        print(f"  Community {comm_id}: {len(buses)} buses (center: {center})")
    
    return communities, bus_to_community, community_centers


def validate_communities(net, communities, bus_to_community):
    """
    Validate quality of community detection.
    
    Metrics:
    1. Modularity - measures separation quality (higher is better, range [-0.5, 1])
    2. Electrical coherence - voltage similarity within communities
    3. Connectivity ratio - internal vs external connections
    """
    print(f"\n[COMMUNITY VALIDATION]")
    
    G = top.create_nxgraph(net, respect_switches=True)
    
    # 1. Modularity Score
    # Convert communities dict to list of sets for networkx
    communities_list = [set(buses) for buses in communities.values()]
    try:
        modularity = nx.algorithms.community.modularity(G, communities_list)
        print(f"  Modularity: {modularity:.4f}", end="")
        if modularity > 0.3:
            print(" ✓ (Good - well-separated communities)")
        elif modularity > 0.1:
            print(" ○ (Moderate separation)")
        else:
            print(" ✗ (Poor separation - consider reclustering)")
    except:
        print("  Modularity: Could not compute")
    
    # 2. Electrical Coherence (voltage std within communities)
    try:
        if hasattr(net, 'res_bus') and len(net.res_bus) > 0:
            community_coherence = []
            for comm_id, buses in communities.items():
                if len(buses) > 1:
                    voltages = [net.res_bus.at[bus, 'vm_pu'] for bus in buses if bus in net.res_bus.index]
                    if len(voltages) > 1:
                        voltage_std = np.std(voltages)
                        community_coherence.append(voltage_std)
            
            if community_coherence:
                avg_coherence = np.mean(community_coherence)
                print(f"  Electrical Coherence (avg voltage std): {avg_coherence:.4f}", end="")
                if avg_coherence < 0.01:
                    print(" ✓ (Highly coherent)")
                elif avg_coherence < 0.05:
                    print(" ○ (Moderately coherent)")
                else:
                    print(" ✗ (Low coherence)")
    except Exception as e:
        print(f"  Electrical Coherence: Could not compute ({e})")
    
    # 3. Connectivity Analysis
    total_internal_edges = 0
    total_external_edges = 0
    
    for edge in G.edges():
        bus1, bus2 = edge
        comm1 = bus_to_community.get(bus1)
        comm2 = bus_to_community.get(bus2)
        
        if comm1 == comm2:
            total_internal_edges += 1
        else:
            total_external_edges += 1
    
    total_edges = total_internal_edges + total_external_edges
    internal_ratio = total_internal_edges / total_edges if total_edges > 0 else 0
    
    print(f"  Internal Connections: {internal_ratio:.1%} ({total_internal_edges}/{total_edges})", end="")
    if internal_ratio > 0.7:
        print(" ✓ (Strong internal connectivity)")
    elif internal_ratio > 0.5:
        print(" ○ (Moderate internal connectivity)")
    else:
        print(" ✗ (Weak internal connectivity)")
    
    # 4. Community Size Distribution
    sizes = [len(buses) for buses in communities.values()]
    print(f"  Size Distribution: min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.1f}")
    
    # Check for singleton communities (size 1) - usually not ideal
    singletons = sum(1 for s in sizes if s == 1)
    if singletons > 0:
        print(f"  ⚠️ Warning: {singletons} singleton communities (consider merging)")
    
    # 5. NEW: Conductance metric (boundary quality)
    print(f"\n  Conductance Analysis:")
    for comm_id, buses in communities.items():
        internal_edges = 0
        external_edges = 0
        
        for bus in buses:
            for neighbor in G.neighbors(bus):
                if neighbor in buses:
                    internal_edges += 1
                else:
                    external_edges += 1
        
        internal_edges = internal_edges // 2  # Each edge counted twice
        conductance = external_edges / min(internal_edges, external_edges) if min(internal_edges, external_edges) > 0 else 0
        
        status = "✓ Good" if conductance < 0.4 else "○ Moderate" if conductance < 0.6 else "✗ High"
        print(f"    Community {comm_id}: Conductance={conductance:.3f} {status}")
    
    # 6. NEW: Impedance coherence (internal impedance quality)
    print(f"\n  Impedance Coherence:")
    G_weighted = create_impedance_weighted_graph(net)
    
    for comm_id, buses in communities.items():
        internal_impedances = []
        
        for bus in buses:
            for neighbor in G_weighted.neighbors(bus):
                if neighbor in buses and G_weighted.has_edge(bus, neighbor):
                    internal_impedances.append(G_weighted[bus][neighbor].get('weight', 0))
        
        if internal_impedances:
            avg_impedance = np.mean(internal_impedances)
            print(f"    Community {comm_id}: Avg internal impedance={avg_impedance:.4f}")
    
    return {
        "modularity": modularity if 'modularity' in locals() else None,
        "internal_ratio": internal_ratio,
        "coherence": avg_coherence if 'avg_coherence' in locals() else None,
        "conductance": conductance if 'conductance' in locals() else None
    }


def merge_singleton_communities(net, communities, bus_to_community):
    """
    Merge singleton communities (size 1) with their nearest neighbor communities.
    Uses electrical distance (shortest path in network graph).
    """
    G = top.create_nxgraph(net, respect_switches=True)
    
    # Identify singletons
    singletons = [comm_id for comm_id, buses in communities.items() if len(buses) == 1]
    
    if len(singletons) == 0:
        return communities, bus_to_community
    
    print(f"\n[COMMUNITY MERGE] Merging {len(singletons)} singleton communities...")
    
    # For each singleton, find nearest community
    for singleton_id in singletons:
        singleton_bus = communities[singleton_id][0]
        
        # Find shortest path to any bus in other communities
        min_distance = float('inf')
        nearest_comm = None
        
        for comm_id, buses in communities.items():
            if comm_id == singleton_id or len(buses) == 1:  # Skip self and other singletons
                continue
            
            for target_bus in buses:
                try:
                    distance = nx.shortest_path_length(G, singleton_bus, target_bus)
                    if distance < min_distance:
                        min_distance = distance
                        nearest_comm = comm_id
                except nx.NetworkXNoPath:
                    continue
        
        if nearest_comm is not None:
            # Merge singleton into nearest community
            communities[nearest_comm].append(singleton_bus)
            bus_to_community[singleton_bus] = nearest_comm
            print(f"  Merged Community {singleton_id} (bus {singleton_bus}) into Community {nearest_comm} (distance={min_distance})")
            
            # Remove singleton community
            del communities[singleton_id]
    
    # Re-index communities to be sequential
    new_communities = {}
    new_bus_to_community = {}
    for new_id, (old_id, buses) in enumerate(sorted(communities.items())):
        new_communities[new_id] = sorted(buses)
        for bus in buses:
            new_bus_to_community[bus] = new_id
    
    print(f"[COMMUNITY MERGE] Result: {len(new_communities)} communities (removed {len(singletons)} singletons)")
    
    return new_communities, new_bus_to_community

def identify_critical_buses(net, communities, bus_to_community):
    """
    Identify critical buses that require special attention:
    1. Bridge buses - connect different communities (high betweenness)
    2. Articulation points - whose removal disconnects the graph
    3. Peripheral buses - low degree, far from community center
    
    These buses are vulnerable and may need individual monitoring.
    
    Related research:
    - "Vulnerability Assessment of Power Systems" (IEEE Trans on Power Systems, 2006)
    - "Critical Node Detection in Power Grids" (Physica A, 2017)
    - "Attack Resilience of Cascading Failures in Power Grids" (Nature Comm, 2016)
    """
    G = top.create_nxgraph(net, respect_switches=True)
    
    print(f"\n[CRITICAL BUS ANALYSIS]")
    
    # 1. Articulation Points (cut vertices)
    articulation_points = list(nx.articulation_points(G))
    print(f"  Articulation Points: {len(articulation_points)} buses")
    print(f"    (Removal would disconnect grid)")
    
    # 2. Bridge Buses (high betweenness, connect communities)
    betweenness = nx.betweenness_centrality(G)
    betweenness_threshold = np.percentile(list(betweenness.values()), 90)
    
    bridge_buses = []
    for bus in betweenness.keys():
        if betweenness[bus] > betweenness_threshold:
            # Check if bus has neighbors in different communities
            neighbors = list(G.neighbors(bus))
            neighbor_comms = set(bus_to_community.get(n, -1) for n in neighbors)
            
            if len(neighbor_comms) > 1:
                bridge_buses.append(bus)
    
    print(f"  Bridge Buses: {len(bridge_buses)} buses")
    print(f"    (Connect different communities, high betweenness)")
    
    # 3. Peripheral Buses (low degree, far from community center)
    peripheral_buses = []
    for comm_id, buses in communities.items():
        if len(buses) < 2:
            continue
        
        # Find community center (bus with highest internal connections)
        max_internal_degree = 0
        center_bus = buses[0]
        
        for bus in buses:
            neighbors = list(G.neighbors(bus))
            internal_neighbors = [n for n in neighbors if bus_to_community.get(n) == comm_id]
            if len(internal_neighbors) > max_internal_degree:
                max_internal_degree = len(internal_neighbors)
                center_bus = bus
        
        # Identify peripheral buses (far from center, low degree)
        for bus in buses:
            degree = G.degree(bus)
            
            # Peripheral criteria: degree <= 2 AND not center
            if degree <= 2 and bus != center_bus:
                try:
                    distance = nx.shortest_path_length(G, bus, center_bus)
                    if distance > 2:  # Far from center
                        peripheral_buses.append(bus)
                except:
                    peripheral_buses.append(bus)
    
    print(f"  Peripheral Buses: {len(peripheral_buses)} buses")
    print(f"    (Low degree, far from community center)")
    
    # 4. Combined Critical Set
    critical_buses = set(articulation_points) | set(bridge_buses) | set(peripheral_buses)
    print(f"  Total Critical Buses: {len(critical_buses)} ({len(critical_buses)/len(G.nodes())*100:.1f}% of grid)")
    
    # Categorize by type
    bus_types = {}
    for bus in G.nodes():
        types = []
        if bus in articulation_points:
            types.append("articulation")
        if bus in bridge_buses:
            types.append("bridge")
        if bus in peripheral_buses:
            types.append("peripheral")
        
        if types:
            bus_types[bus] = types
        else:
            bus_types[bus] = ["normal"]
    
    return {
        "articulation_points": articulation_points,
        "bridge_buses": bridge_buses,
        "peripheral_buses": peripheral_buses,
        "critical_buses": list(critical_buses),
        "bus_types": bus_types
    }


# =============================================================================
# IMPROVED VISUALIZATION FUNCTIONS (ALL INTEGRATED)
# =============================================================================

def ensure_generic_coords_improved(net, layout_method='kamada_kawai'):
    """
    Generate coordinates using various graph layout algorithms.
    
    Args:
        net: pandapower network
        layout_method: 'kamada_kawai', 'spring', 'circular', 'shell', 'spectral'
    """
    G = top.create_nxgraph(net, respect_switches=True)
    
    # Choose layout algorithm
    if layout_method == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(G, scale=2)
    elif layout_method == 'spring':
        pos = nx.spring_layout(G, k=0.5, iterations=50, scale=2, seed=42)
    elif layout_method == 'circular':
        pos = nx.circular_layout(G, scale=2)
    elif layout_method == 'shell':
        degrees = dict(G.degree())
        sorted_nodes = sorted(G.nodes(), key=lambda x: degrees[x], reverse=True)
        n = len(sorted_nodes)
        shells = [sorted_nodes[:n//3], sorted_nodes[n//3:2*n//3], sorted_nodes[2*n//3:]]
        pos = nx.shell_layout(G, nlist=shells, scale=2)
    elif layout_method == 'spectral':
        pos = nx.spectral_layout(G, scale=2)
    else:
        pos = nx.kamada_kawai_layout(G, scale=2)
    
    net.bus_geodata = pd.DataFrame({
        "x": [pos[i][0] for i in range(len(net.bus))],
        "y": [pos[i][1] for i in range(len(net.bus))]
    })
    return net


def visualize_physical_topology_clear(net, pmu_buses, leader_pmus, critical_bus_info,
                                     config, layout_method='kamada_kawai',
                                     show_labels=True, show_grid=True,
                                     title="IEEE-118 Physical Grid Layout"):
    """
    Create a CLEAR physical topology visualization with bus labels and coordinate grid.
    """
    ensure_generic_coords_improved(net, layout_method=layout_method)
    
    fig, ax = plt.subplots(figsize=(18, 14), dpi=config.DPI)
    
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    if show_grid:
        ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, color='gray')
    
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.6, edge_color='#CCCCCC', 
                          alpha=0.4, style='solid')
    
    pmu_set = set(pmu_buses)
    leader_set = set(leader_pmus)
    follower_set = pmu_set - leader_set
    crit_set = set(critical_bus_info.get("critical_buses", []))
    
    # Draw buses by category
    normal_buses = [b for b in range(len(net.bus)) 
                   if b not in pmu_set and b not in crit_set]
    if normal_buses:
        xs = [pos[b][0] for b in normal_buses]
        ys = [pos[b][1] for b in normal_buses]
        ax.scatter(xs, ys, s=80, c='#D3D3D3', marker='o',
                  edgecolors='black', linewidths=0.5, zorder=3, 
                  alpha=0.6, label='Regular Bus')
    
    critical_non_pmu = [b for b in crit_set if b not in pmu_set]
    if critical_non_pmu:
        xs = [pos[b][0] for b in critical_non_pmu]
        ys = [pos[b][1] for b in critical_non_pmu]
        ax.scatter(xs, ys, s=120, c='#FF69B4', marker='D',
                  edgecolors='black', linewidths=1.0, zorder=4,
                  label='Critical Bus')
    
    if follower_set:
        xs = [pos[b][0] for b in sorted(follower_set)]
        ys = [pos[b][1] for b in sorted(follower_set)]
        ax.scatter(xs, ys, s=200, c='#4A90E2', marker='o',
                  edgecolors='black', linewidths=1.2, zorder=5,
                  label='PMU (Follower)')
    
    if leader_set:
        xs = [pos[b][0] for b in sorted(leader_set)]
        ys = [pos[b][1] for b in sorted(leader_set)]
        ax.scatter(xs, ys, s=300, c='#E74C3C', marker='s',
                  edgecolors='black', linewidths=1.5, zorder=6,
                  label='PMU (Leader)')
    
    critical_leaders = leader_set & crit_set
    if critical_leaders:
        xs = [pos[b][0] for b in sorted(critical_leaders)]
        ys = [pos[b][1] for b in sorted(critical_leaders)]
        ax.scatter(xs, ys, s=400, facecolors='none',
                  edgecolors='red', linewidths=3.0, zorder=7,
                  label='Critical PMU Leader', alpha=0.7)
    
    if show_labels:
        buses_to_label = pmu_set | crit_set
        for bus in buses_to_label:
            x, y = pos[bus]
            ax.annotate(f'{bus}', (x, y), xytext=(3, 3), 
                       textcoords='offset points',
                       fontsize=7, fontweight='bold',
                       color='black',
                       bbox=dict(boxstyle='round,pad=0.2', 
                               facecolor='white', 
                               edgecolor='none',
                               alpha=0.7),
                       zorder=8)
    
    ax.set_title(f'{title}\nLayout: {layout_method.replace("_", " ").title()}',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.95,
             edgecolor='black', fancybox=True, shadow=True)
    
    stats_text = f"""Grid Statistics:
Total Buses: {len(net.bus)}
PMU Leaders: {len(leader_set)}
PMU Followers: {len(follower_set)}
Critical Buses: {len(crit_set)}
Critical Leaders: {len(critical_leaders)}
Lines: {len(net.line)}"""
    
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='bottom',
           bbox=dict(boxstyle='round', facecolor='lightyellow', 
                    alpha=0.9, edgecolor='black'),
           family='monospace')
    
    ax.set_aspect('equal')
    ax.margins(0.05)
    ax.set_xlabel('X Coordinate (arbitrary units)', fontsize=12)
    ax.set_ylabel('Y Coordinate (arbitrary units)', fontsize=12)
    
    return fig, ax


def visualize_multiple_layouts(net, pmu_buses, leader_pmus, critical_bus_info, config):
    """Create a comparison of different layout algorithms."""
    layouts = ['kamada_kawai', 'spring', 'circular', 'spectral']
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16), dpi=config.DPI)
    axes = axes.flatten()
    
    for idx, layout in enumerate(layouts):
        ax = axes[idx]
        ensure_generic_coords_improved(net, layout_method=layout)
        
        G = top.create_nxgraph(net, respect_switches=True)
        geo = net.bus_geodata
        pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
        
        nx.draw_networkx_edges(G, pos, ax=ax, width=0.4, 
                              edge_color='gray', alpha=0.3)
        
        pmu_set = set(pmu_buses)
        leader_set = set(leader_pmus)
        
        nodes = list(G.nodes())
        colors = []
        sizes = []
        
        for node in nodes:
            if node in leader_set:
                colors.append('#E74C3C')
                sizes.append(100)
            elif node in pmu_set:
                colors.append('#4A90E2')
                sizes.append(60)
            else:
                colors.append('#D3D3D3')
                sizes.append(30)
        
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=nodes,
                              node_color=colors, node_size=sizes,
                              edgecolors='black', linewidths=0.5)
        
        ax.set_title(f'{layout.replace("_", " ").title()} Layout',
                    fontsize=14, fontweight='bold')
        ax.set_aspect('equal')
        ax.axis('off')
    
    plt.tight_layout()
    return fig


def visualize_connectivity_heatmap(net, pmu_buses, config):
    """Show connectivity density as a heatmap overlay on physical layout."""
    ensure_generic_coords_improved(net, layout_method='kamada_kawai')
    
    fig, ax = plt.subplots(figsize=(16, 12), dpi=config.DPI)
    
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    degrees = dict(G.degree())
    
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.5, 
                          edge_color='gray', alpha=0.2)
    
    nodes = list(G.nodes())
    xs = [pos[n][0] for n in nodes]
    ys = [pos[n][1] for n in nodes]
    degrees_list = [degrees[n] for n in nodes]
    
    scatter = ax.scatter(xs, ys, s=150, c=degrees_list, 
                        cmap='YlOrRd', edgecolors='black', 
                        linewidths=0.8, zorder=5)
    
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Node Degree (Number of Connections)', 
                   fontsize=12, rotation=270, labelpad=20)
    
    pmu_set = set(pmu_buses)
    pmu_nodes = [n for n in nodes if n in pmu_set]
    if pmu_nodes:
        xs_pmu = [pos[n][0] for n in pmu_nodes]
        ys_pmu = [pos[n][1] for n in pmu_nodes]
        ax.scatter(xs_pmu, ys_pmu, s=200, facecolors='none',
                  edgecolors='blue', linewidths=2.5, zorder=6,
                  label='PMU Location')
    
    ax.set_title('Grid Connectivity Density\n(Node Degree Heatmap)',
                fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    
    return fig


def create_interactive_overview(net, pmu_buses, leader_pmus, communities, 
                               bus_to_community, critical_bus_info, config):
    """Create a comprehensive overview with multiple panels."""
    fig = plt.figure(figsize=(24, 12), dpi=config.DPI)
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    ensure_generic_coords_improved(net, layout_method='kamada_kawai')
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    pmu_set = set(pmu_buses)
    leader_set = set(leader_pmus)
    crit_set = set(critical_bus_info.get("critical_buses", []))
    
    # Panel 1: PMU Placement
    ax1 = fig.add_subplot(gs[0, 0])
    nx.draw_networkx_edges(G, pos, ax=ax1, width=0.4, edge_color='gray', alpha=0.3)
    colors1 = ['#E74C3C' if n in leader_set else '#4A90E2' if n in pmu_set else '#D3D3D3' 
               for n in G.nodes()]
    sizes1 = [100 if n in leader_set else 60 if n in pmu_set else 20 
              for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_color=colors1, 
                          node_size=sizes1, edgecolors='black', linewidths=0.5)
    ax1.set_title('PMU Placement', fontweight='bold')
    ax1.axis('off')
    
    # Panel 2: Communities
    ax2 = fig.add_subplot(gs[0, 1])
    nx.draw_networkx_edges(G, pos, ax=ax2, width=0.4, edge_color='gray', alpha=0.3)
    comm_ids = [bus_to_community.get(n, -1) for n in G.nodes()]
    unique_comms = sorted(set(comm_ids))
    comm_to_idx = {c: i for i, c in enumerate(unique_comms)}
    colors2 = [comm_to_idx[c] for c in comm_ids]
    nx.draw_networkx_nodes(G, pos, ax=ax2, node_color=colors2, 
                          cmap=plt.cm.tab20, node_size=50,
                          edgecolors='black', linewidths=0.5)
    ax2.set_title(f'Electrical Communities ({len(communities)})', fontweight='bold')
    ax2.axis('off')
    
    # Panel 3: Critical buses
    ax3 = fig.add_subplot(gs[0, 2])
    nx.draw_networkx_edges(G, pos, ax=ax3, width=0.4, edge_color='gray', alpha=0.2)
    normal = [n for n in G.nodes() if n not in crit_set]
    xs_n = [pos[n][0] for n in normal]
    ys_n = [pos[n][1] for n in normal]
    ax3.scatter(xs_n, ys_n, s=20, c='lightgray', alpha=0.3, edgecolors='none')
    
    artic = critical_bus_info['articulation_points']
    bridge = critical_bus_info['bridge_buses']
    periph = critical_bus_info['peripheral_buses']
    
    if artic:
        xs = [pos[n][0] for n in artic]
        ys = [pos[n][1] for n in artic]
        ax3.scatter(xs, ys, s=80, c='red', marker='D', edgecolors='black',
                   linewidths=0.8, label='Articulation', alpha=0.8)
    if bridge:
        xs = [pos[n][0] for n in bridge]
        ys = [pos[n][1] for n in bridge]
        ax3.scatter(xs, ys, s=80, c='orange', marker='^', edgecolors='black',
                   linewidths=0.8, label='Bridge', alpha=0.8)
    if periph:
        xs = [pos[n][0] for n in periph]
        ys = [pos[n][1] for n in periph]
        ax3.scatter(xs, ys, s=80, c='purple', marker='v', edgecolors='black',
                   linewidths=0.8, label='Peripheral', alpha=0.8)
    
    ax3.set_title('Critical Bus Types', fontweight='bold')
    ax3.legend(fontsize=8, loc='upper right')
    ax3.axis('off')
    
    # Panel 4: Degree distribution
    ax4 = fig.add_subplot(gs[1, 0])
    degrees = [G.degree(n) for n in G.nodes()]
    ax4.hist(degrees, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax4.set_xlabel('Node Degree')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Connectivity Distribution', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # Panel 5: PMU coverage by community
    ax5 = fig.add_subplot(gs[1, 1])
    comm_pmu_counts = {}
    comm_sizes = {}
    for comm_id, buses in communities.items():
        comm_sizes[comm_id] = len(buses)
        comm_pmu_counts[comm_id] = sum(1 for b in buses if b in pmu_set)
    
    coverage = [comm_pmu_counts[c] / comm_sizes[c] * 100 for c in sorted(communities.keys())]
    ax5.bar(range(len(coverage)), coverage, color='steelblue', 
           edgecolor='black', alpha=0.7)
    ax5.set_xlabel('Community ID')
    ax5.set_ylabel('PMU Coverage (%)')
    ax5.set_title('PMU Coverage by Community', fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.set_ylim([0, 100])
    
    # Panel 6: Summary statistics
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary = f"""
    ╔════════════════════════════════════╗
    ║   IEEE 118-Bus Grid Summary        ║
    ╠════════════════════════════════════╣
    ║  Total Buses:            {len(net.bus):>6}     ║
    ║  Total Lines:            {len(net.line):>6}     ║
    ║  Generators:             {len(net.gen):>6}     ║
    ║                                    ║
    ║  PMU Deployment:                   ║
    ║    Total PMUs:           {len(pmu_set):>6}     ║
    ║    Leaders:              {len(leader_set):>6}     ║
    ║    Followers:            {len(pmu_set - leader_set):>6}     ║
    ║    Coverage:             {len(pmu_set)/len(net.bus)*100:>5.1f}%    ║
    ║                                    ║
    ║  Network Analysis:                 ║
    ║    Communities:          {len(communities):>6}     ║
    ║    Critical Buses:       {len(crit_set):>6}     ║
    ║    Avg Degree:           {np.mean([G.degree(n) for n in G.nodes()]):>6.2f}     ║
    ║    Max Degree:           {max(G.degree(n) for n in G.nodes()):>6}     ║
    ║                                    ║
    ║  Critical Bus Types:               ║
    ║    Articulation:         {len(artic):>6}     ║
    ║    Bridge:               {len(bridge):>6}     ║
    ║    Peripheral:           {len(periph):>6}     ║
    ╚════════════════════════════════════╝
    """
    
    ax6.text(0.1, 0.5, summary, fontsize=11, family='monospace',
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', 
                     alpha=0.9, edgecolor='black', linewidth=2))
    
    fig.suptitle('IEEE 118-Bus Power Grid: Comprehensive Overview', 
                fontsize=18, fontweight='bold', y=0.98)
    
    return fig


def visualize_regional_zoom(net, pmu_buses, leader_pmus, critical_bus_info,
                           config, region_buses, zoom_title="Regional View"):
    """Create a zoomed-in view of a specific region of the grid."""
    ensure_generic_coords_improved(net, layout_method='kamada_kawai')
    
    fig, ax = plt.subplots(figsize=(12, 10), dpi=config.DPI)
    
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    region_set = set(region_buses)
    neighbors_set = set()
    for bus in region_buses:
        neighbors_set.update(G.neighbors(bus))
    
    all_buses = region_set | neighbors_set
    subG = G.subgraph(all_buses)
    
    nx.draw_networkx_edges(subG, pos, ax=ax, width=1.0, 
                          edge_color='gray', alpha=0.5)
    
    pmu_set = set(pmu_buses)
    leader_set = set(leader_pmus)
    crit_set = set(critical_bus_info.get("critical_buses", []))
    
    for bus in all_buses:
        x, y = pos[bus]
        
        if bus in region_set:
            alpha = 1.0
            size = 250
        else:
            alpha = 0.3
            size = 100
        
        if bus in leader_set:
            color = '#E74C3C'
            marker = 's'
            size *= 1.2
        elif bus in pmu_set:
            color = '#4A90E2'
            marker = 'o'
        elif bus in crit_set:
            color = '#FF69B4'
            marker = 'D'
        else:
            color = '#D3D3D3'
            marker = 'o'
        
        ax.scatter(x, y, s=size, c=color, marker=marker,
                  edgecolors='black', linewidths=1.0, 
                  alpha=alpha, zorder=5)
        
        if bus in region_set:
            ax.annotate(f'{bus}', (x, y), 
                       fontsize=10, fontweight='bold',
                       ha='center', va='center',
                       color='white' if bus in pmu_set else 'black',
                       bbox=dict(boxstyle='round,pad=0.3',
                               facecolor=color if bus in pmu_set else 'white',
                               edgecolor='black',
                               alpha=0.8),
                       zorder=10)
    
    ax.set_title(zoom_title, fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    
    return fig, ax


def generate_all_improved_visualizations(net, pmu_buses, leader_pmus, communities,
                                        bus_to_community, critical_bus_info, config):
    """Generate all improved visualization types."""
    
    print(f"\n[VIZ] Generating improved physical topology visualizations...")
    
    # 1. Clear physical layouts (multiple)
    for layout in ['kamada_kawai', 'spring', 'circular']:
        fig, ax = visualize_physical_topology_clear(
            net, pmu_buses, leader_pmus, critical_bus_info, config,
            layout_method=layout, show_labels=True, show_grid=True,
            title=f"IEEE-118 Physical Grid Layout ({layout.replace('_', ' ').title()})"
        )
        path = config.VIZ_DIR / f"topology_physical_{layout}_labeled.png"
        fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
        plt.close(fig)
        print(f"  ✓ Saved: {path.name}")
    
    # 2. Layout comparison
    fig = visualize_multiple_layouts(net, pmu_buses, leader_pmus, 
                                     critical_bus_info, config)
    path = config.VIZ_DIR / "topology_layout_comparison.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    # 3. Connectivity heatmap
    fig = visualize_connectivity_heatmap(net, pmu_buses, config)
    path = config.VIZ_DIR / "topology_connectivity_heatmap.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    # 4. Interactive overview
    fig = create_interactive_overview(net, pmu_buses, leader_pmus, communities,
                                     bus_to_community, critical_bus_info, config)
    path = config.VIZ_DIR / "topology_comprehensive_overview.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    # 5. Regional zoom views
    G = top.create_nxgraph(net, respect_switches=True)
    degrees = dict(G.degree())
    
    high_degree_buses = sorted(G.nodes(), key=lambda x: degrees[x], reverse=True)[:20]
    fig, ax = visualize_regional_zoom(net, pmu_buses, leader_pmus, critical_bus_info,
                                     config, high_degree_buses, 
                                     zoom_title="High-Connectivity Region (Network Hubs)")
    path = config.VIZ_DIR / "topology_zoom_high_connectivity.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    pmu_neighbors = set(pmu_buses[:15])
    for bus in list(pmu_neighbors)[:5]:
        pmu_neighbors.update(G.neighbors(bus))
    fig, ax = visualize_regional_zoom(net, pmu_buses, leader_pmus, critical_bus_info,
                                     config, list(pmu_neighbors), 
                                     zoom_title="PMU-Dense Region")
    path = config.VIZ_DIR / "topology_zoom_pmu_region.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    critical_region = list(critical_bus_info['critical_buses'][:15])
    fig, ax = visualize_regional_zoom(net, pmu_buses, leader_pmus, critical_bus_info,
                                     config, critical_region,
                                     zoom_title="Critical Bus Region")
    path = config.VIZ_DIR / "topology_zoom_critical_region.png"
    fig.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close(fig)
    print(f"  ✓ Saved: {path.name}")
    
    print(f"[VIZ] ✓ All improved visualizations generated!")

def visualize_community_comparison(net, config):
    """
    Compare basic Louvain vs enhanced impedance-weighted communities.
    Shows the improvement from electrical weighting.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10), dpi=config.DPI)
    
    ensure_generic_coords_improved(net, layout_method='kamada_kawai')
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    # LEFT: Basic Louvain (old method)
    from networkx.algorithms import community as nx_comm
    basic_communities = nx_comm.louvain_communities(G, seed=42)
    
    basic_comm_dict = {}
    for comm_id, comm_set in enumerate(basic_communities):
        for bus in comm_set:
            basic_comm_dict[bus] = comm_id
    
    colors1 = [basic_comm_dict.get(n, -1) for n in G.nodes()]
    
    nx.draw_networkx_edges(G, pos, ax=ax1, width=0.4, edge_color='gray', alpha=0.3)
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_color=colors1, 
                          cmap=plt.cm.tab20, node_size=50,
                          edgecolors='black', linewidths=0.5)
    ax1.set_title(f'Basic Louvain\n({len(basic_communities)} communities)', 
                 fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # RIGHT: Enhanced method (load from current detection)
    # This will be filled when you call this function with actual enhanced communities
    ax2.set_title('Enhanced Impedance-Weighted\n(to be generated)', 
                 fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    fig.suptitle('Community Detection Comparison', fontsize=16, fontweight='bold')
    
    path = config.VIZ_DIR / "community_comparison.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close()
    print(f"[VIZ] Community comparison saved: {path.name}")

# =============================================================================
# LEGACY VISUALIZATION FUNCTIONS (kept for compatibility)
# =============================================================================
def visualize_topology(net,
                       communities,
                       bus_to_community,
                       pmu_buses,
                       leader_pmus,
                       follower_pmus,
                       critical_bus_info,
                       config: Config,
                       title="IEEE-118 Topology: Communities, PMUs, Critical Buses"):
    """
    Draw the grid topology with:
      - node color = community
      - larger nodes = PMU buses (leaders slightly larger)
      - red edge outlines for 'critical' buses (articulation / bridge / peripheral)
    Saves PNG and GraphML.
    """
    # 1) Make graph & layout
    G = top.create_nxgraph(net, respect_switches=True)
    pos = nx.kamada_kawai_layout(G)

    # 2) Build node attributes
    nodes = list(G.nodes())
    comm_ids = [bus_to_community.get(n, -1) for n in nodes]
    # map communities to [0..K-1]
    uniq = {c:i for i,c in enumerate(sorted(set(comm_ids)))}
    comm_idx = [uniq[c] for c in comm_ids]

    is_pmu = set(map(int, pmu_buses))
    is_leader = set(map(int, leader_pmus))
    is_follower = set(map(int, follower_pmus))
    is_crit = set(map(int, critical_bus_info["critical_buses"]))

    sizes = []
    for n in nodes:
        if n in is_leader:
            sizes.append(120)     # leaders biggest
        elif n in is_pmu:
            sizes.append(70)      # other PMUs
        else:
            sizes.append(30)      # non-PMU

    # 3) Draw
    plt.figure(figsize=config.FIGSIZE_LARGE, dpi=config.DPI)
    # edges first
    nx.draw_networkx_edges(G, pos, width=0.5, alpha=0.6)

    # draw nodes (all) colored by community
    nodes_collection = nx.draw_networkx_nodes(
        G, pos,
        nodelist=nodes,
        node_size=sizes,
        node_color=comm_idx,
        cmap=plt.cm.get_cmap('tab20'),
        linewidths=0.5,
        edgecolors='black'
    )

    # outline critical buses with thicker edge
    crit_nodes = [n for n in nodes if n in is_crit]
    if crit_nodes:
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=crit_nodes,
            node_size=[sizes[nodes.index(n)] for n in crit_nodes],
            node_color=[comm_idx[nodes.index(n)] for n in crit_nodes],
            cmap=plt.cm.get_cmap('tab20'),
            linewidths=2.5, edgecolors='red', alpha=0.9
        )

    # minimal legend proxies
    legend_handles = [
        Line2D([0],[0], marker='o', linestyle='', markersize=10, markerfacecolor='gray', markeredgecolor='black', label='Bus (no PMU)'),
        Line2D([0],[0], marker='o', linestyle='', markersize=12, markerfacecolor='gray', markeredgecolor='black', label='PMU'),
        Line2D([0],[0], marker='o', linestyle='', markersize=14, markerfacecolor='gray', markeredgecolor='black', label='PMU (Leader)'),
        Line2D([0],[0], marker='o', linestyle='', markersize=12, markerfacecolor='gray', markeredgecolor='red', label='Critical bus outline')
    ]
    plt.legend(handles=legend_handles, loc='lower left', frameon=False)
    plt.title(title)
    plt.axis('off')

    config.VIZ_DIR.mkdir(exist_ok=True, parents=True)
    png_path = config.VIZ_DIR / "topology_communities.png"
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()

    # also export a GraphML for Gephi/NetworkX inspection
    graphml_path = config.VIZ_DIR / "ieee118_graph.graphml"
    nx.write_graphml(G, graphml_path)

    print(f"[SAVE] Topology figure → {png_path}")
    print(f"[SAVE] GraphML (for Gephi) → {graphml_path}")


def visualize_physical_topology(net,
                                pmu_buses,
                                leader_pmus,
                                critical_bus_info,
                                config: Config,
                                title="IEEE-118 One-Line (physical)"):
    """
    Physical-style one-line topology using pandapower's generic coordinates.
    Saves PNG to results_118bus_enhanced/visualizations/topology_physical.png
    """
    # Ensure coordinates exist (idempotent)
    ensure_generic_coords(net)

    fig, ax = plt.subplots(figsize=config.FIGSIZE_LARGE, dpi=config.DPI)
    
    # Base lines + buses
    try:
        ppplot.simple_plot(net, ax=ax, bus_size=8, line_width=0.8, show_plot=False)
    except TypeError:
        # older pandapower versions
        ppplot.simple_plot(net, ax=ax, bus_size=8, line_width=0.8)

    # Optional overlays (PMUs/leaders/critical outline)
    geo = getattr(net, "bus_geodata", None)
    if geo is not None and len(geo) > 0:
        def xy_for(buses):
            xs, ys = [], []
            for b in buses:
                if b in geo.index:
                    xs.append(geo.at[b, "x"]); ys.append(geo.at[b, "y"])
            return xs, ys

        pmu_set = set(map(int, pmu_buses))
        leader_set = set(map(int, leader_pmus))
        follower_set = pmu_set - leader_set
        crit_set = set(map(int, critical_bus_info.get("critical_buses", [])))

        if follower_set:
            xs, ys = xy_for(sorted(follower_set))
            ax.scatter(xs, ys, s=35, edgecolors='black', linewidths=0.6, zorder=5)
        if leader_set:
            xs, ys = xy_for(sorted(leader_set))
            ax.scatter(xs, ys, s=70, edgecolors='black', linewidths=0.8, zorder=6)
        if crit_set:
            xs, ys = xy_for(sorted(crit_set))
            ax.scatter(xs, ys, s=90, facecolors='none', edgecolors='red', linewidths=2.0, zorder=7)

    ax.set_title(title)
    ax.set_axis_off()
    config.VIZ_DIR.mkdir(exist_ok=True, parents=True)
    path = config.VIZ_DIR / "topology_physical.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] Physical one-line figure → {path}")


def visualize_network_graph_with_communities(net, communities, bus_to_community,
                                             pmu_buses, leader_pmus, critical_bus_info,
                                             config: Config,
                                             title="IEEE-118 Network Graph with Communities"):
    """Create a network graph visualization colored by community."""
    G = top.create_nxgraph(net, respect_switches=True)
    pos = nx.kamada_kawai_layout(G, scale=2)
    
    fig, ax = plt.subplots(figsize=config.FIGSIZE_LARGE, dpi=config.DPI)
    
    # Get community colors
    nodes = list(G.nodes())
    comm_ids = [bus_to_community.get(n, -1) for n in nodes]
    unique_comms = sorted(set(comm_ids))
    comm_to_idx = {c: i for i, c in enumerate(unique_comms)}
    comm_idx = [comm_to_idx[c] for c in comm_ids]
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, width=config.SIZE['line_width'],
                          edge_color=config.COLORS['line'], alpha=0.5)
    
    # Draw nodes by size and community color
    pmu_set = set(pmu_buses)
    leader_set = set(leader_pmus)
    crit_set = set(critical_bus_info.get("critical_buses", []))
    
    sizes = []
    for n in nodes:
        if n in leader_set:
            sizes.append(config.SIZE['pmu_leader'])
        elif n in pmu_set:
            sizes.append(config.SIZE['pmu_follower'])
        else:
            sizes.append(config.SIZE['normal_bus'])
    
    # Draw all nodes with community colors
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        nodelist=nodes,
        node_size=sizes,
        node_color=comm_idx,
        cmap=plt.cm.get_cmap(config.COLORS['community_palette']),
        linewidths=0.5,
        edgecolors='black',
        alpha=0.9
    )
    
    # Outline critical buses
    crit_nodes = [n for n in nodes if n in crit_set]
    if crit_nodes:
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            nodelist=crit_nodes,
            node_size=[sizes[nodes.index(n)] * 1.3 for n in crit_nodes],
            node_color=[comm_idx[nodes.index(n)] for n in crit_nodes],
            cmap=plt.cm.get_cmap(config.COLORS['community_palette']),
            linewidths=config.SIZE['critical_line_width'],
            edgecolors=config.COLORS['critical_outline'],
            alpha=0.9
        )
    
    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=8, label=f'Regular Bus', markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=config.COLORS['pmu_follower'],
               markersize=11, label=f'PMU (Follower)', markeredgecolor='black'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=config.COLORS['pmu_leader'],
               markersize=12, label=f'PMU (Leader)', markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=11, label=f'Critical Bus (outline)',
               markeredgecolor=config.COLORS['critical_outline'], markeredgewidth=2),
        mpatches.Patch(color='none', label=f'\n{len(communities)} Communities (colored)')
    ]
    
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.9)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')
    
    path = config.VIZ_DIR / "topology_network_graph.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close()
    print(f"[SAVE] Network graph figure → {path}")


def visualize_critical_buses_detailed(net, critical_bus_info, pmu_buses, leader_pmus,
                                      config: Config,
                                      title="IEEE-118 Critical Bus Analysis"):
    """Detailed visualization of critical buses by type."""
    ensure_generic_coords(net)
    
    fig, ax = plt.subplots(figsize=config.FIGSIZE_LARGE, dpi=config.DPI)
    
    # Draw base network
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    
    nx.draw_networkx_edges(G, pos, ax=ax, width=config.SIZE['line_width'],
                          edge_color=config.COLORS['line'], alpha=0.4)
    
    def get_xy(buses):
        xs, ys = [], []
        for b in buses:
            if b in geo.index:
                xs.append(geo.at[b, "x"])
                ys.append(geo.at[b, "y"])
        return xs, ys
    
    # Normal buses (light gray, small)
    normal_buses = [b for b in range(len(net.bus))
                   if b not in critical_bus_info['critical_buses']]
    xs, ys = get_xy(normal_buses)
    ax.scatter(xs, ys, s=20, c=config.COLORS['normal_bus'],
              edgecolors='none', alpha=0.3, zorder=1)
    
    # Articulation points (red)
    xs, ys = get_xy(critical_bus_info['articulation_points'])
    ax.scatter(xs, ys, s=config.SIZE['critical_bus'], c=config.COLORS['articulation'],
              edgecolors='black', linewidths=1.0, zorder=5, label='Articulation Point', marker='D')
    
    # Bridge buses (orange)
    xs, ys = get_xy(critical_bus_info['bridge_buses'])
    ax.scatter(xs, ys, s=config.SIZE['critical_bus'], c=config.COLORS['bridge'],
              edgecolors='black', linewidths=1.0, zorder=4, label='Bridge Bus', marker='^')
    
    # Peripheral buses (purple)
    xs, ys = get_xy(critical_bus_info['peripheral_buses'])
    ax.scatter(xs, ys, s=config.SIZE['critical_bus'], c=config.COLORS['peripheral'],
              edgecolors='black', linewidths=1.0, zorder=3, label='Peripheral Bus', marker='v')
    
    # Overlay PMU leaders (if they're critical)
    leader_set = set(leader_pmus)
    crit_set = set(critical_bus_info['critical_buses'])
    critical_leaders = leader_set & crit_set
    
    if critical_leaders:
        xs, ys = get_xy(sorted(critical_leaders))
        ax.scatter(xs, ys, s=config.SIZE['pmu_leader']*1.5, facecolors='none',
                  edgecolors='blue', linewidths=3.0, zorder=8,
                  label='Critical PMU Leader', alpha=0.8)
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.set_axis_off()
    
    # Add statistics text
    stats_text = f"""Critical Bus Statistics:
Articulation Points: {len(critical_bus_info['articulation_points'])}
Bridge Buses: {len(critical_bus_info['bridge_buses'])}
Peripheral Buses: {len(critical_bus_info['peripheral_buses'])}
Total Critical: {len(critical_bus_info['critical_buses'])}
Critical PMU Leaders: {len(critical_leaders)}"""
    
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes,
           fontsize=9, verticalalignment='bottom',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    path = config.VIZ_DIR / "topology_critical_buses.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close()
    print(f"[SAVE] Critical buses figure → {path}")


def visualize_pmu_coverage(net, pmu_buses, leader_pmus, config: Config,
                          title="IEEE-118 PMU Coverage Analysis"):
    """Visualize PMU coverage and importance."""
    ensure_generic_coords(net)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), dpi=config.DPI)
    
    G = top.create_nxgraph(net, respect_switches=True)
    geo = net.bus_geodata
    
    def get_xy(buses):
        xs, ys = [], []
        for b in buses:
            if b in geo.index:
                xs.append(geo.at[b, "x"])
                ys.append(geo.at[b, "y"])
        return xs, ys
    
    # === LEFT PLOT: PMU Coverage ===
    pos = {i: (geo.at[i, 'x'], geo.at[i, 'y']) for i in range(len(net.bus))}
    nx.draw_networkx_edges(G, pos, ax=ax1, width=0.5, edge_color='gray', alpha=0.3)
    
    pmu_set = set(pmu_buses)
    leader_set = set(leader_pmus)
    
    # Non-PMU buses
    non_pmu = [b for b in range(len(net.bus)) if b not in pmu_set]
    xs, ys = get_xy(non_pmu)
    ax1.scatter(xs, ys, s=20, c='lightgray', edgecolors='none', alpha=0.5, label='No PMU')
    
    # PMU followers
    followers = pmu_set - leader_set
    xs, ys = get_xy(sorted(followers))
    ax1.scatter(xs, ys, s=70, c=config.COLORS['pmu_follower'],
               edgecolors='black', linewidths=0.8, zorder=5, label='PMU (Follower)')
    
    # PMU leaders
    xs, ys = get_xy(sorted(leader_set))
    ax1.scatter(xs, ys, s=120, c=config.COLORS['pmu_leader'],
               edgecolors='black', linewidths=1.0, zorder=6, label='PMU (Leader)', marker='s')
    
    ax1.set_title('PMU Placement', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.axis('off')
    
    # === RIGHT PLOT: PMU Importance (Betweenness Centrality) ===
    betweenness = nx.betweenness_centrality(G)
    pmu_betweenness = {bus: betweenness[bus] for bus in pmu_buses}
    
    # Normalize for color mapping
    bet_values = list(pmu_betweenness.values())
    
    nx.draw_networkx_edges(G, pos, ax=ax2, width=0.5, edge_color='gray', alpha=0.3)
    
    # Draw PMUs colored by betweenness
    xs, ys, colors, sizes = [], [], [], []
    for bus in pmu_buses:
        if bus in geo.index:
            xs.append(geo.at[bus, 'x'])
            ys.append(geo.at[bus, 'y'])
            colors.append(pmu_betweenness[bus])
            sizes.append(100 if bus in leader_set else 60)
    
    scatter = ax2.scatter(xs, ys, s=sizes, c=colors, cmap='YlOrRd',
                         edgecolors='black', linewidths=0.8, zorder=5)
    
    # Non-PMU buses (faded)
    xs, ys = get_xy(non_pmu)
    ax2.scatter(xs, ys, s=15, c='lightgray', edgecolors='none', alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('Betweenness Centrality', fontsize=10)
    
    ax2.set_title('PMU Importance (Betweenness)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # Add statistics
    stats_text = f"""PMU Statistics:
Total PMUs: {len(pmu_buses)}
Leader PMUs: {len(leader_set)}
Follower PMUs: {len(followers)}
Coverage: {len(pmu_buses)/len(net.bus)*100:.1f}%
Avg Betweenness: {np.mean(bet_values):.4f}"""
    
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    path = config.VIZ_DIR / "topology_pmu_coverage.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=config.DPI)
    plt.close()
    print(f"[SAVE] PMU coverage figure → {path}")


def add_hierarchical_detection_features(df, critical_bus_info):
    """
    Add features indicating bus criticality for hierarchical detection.
    
    Approach from:
    - "Multi-Scale Detection of Cyber Attacks on Smart Grids" (IEEE SmartGridComm, 2019)
    - "Hierarchical Intrusion Detection for Industrial Control Systems" (ACM CCS, 2015)
    """
    # Add bus type indicators
    df["is_articulation"] = df["bus"].isin(critical_bus_info["articulation_points"]).astype(int)
    df["is_bridge"] = df["bus"].isin(critical_bus_info["bridge_buses"]).astype(int)
    df["is_peripheral"] = df["bus"].isin(critical_bus_info["peripheral_buses"]).astype(int)
    df["is_critical"] = df["bus"].isin(critical_bus_info["critical_buses"]).astype(int)
    
    print(f"\n[HIERARCHICAL FEATURES]")
    print(f"  Added 4 new features for critical bus detection")
    print(f"  Critical buses: {df['is_critical'].sum()} samples")
    
    return df


# =============================================================================
# LOAD PROFILE GENERATION
# =============================================================================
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


# =============================================================================
# KALMAN FILTER FOR STATE ESTIMATION
# =============================================================================
class KalmanFilter1D:
    """Simple 1D Kalman filter for voltage tracking."""
    
    def __init__(self, x0: float, P0: float, Q: float, R: float):
        self.x = x0          # State estimate
        self.P = P0          # Error covariance
        self.Q = Q           # Process noise
        self.R = R           # Measurement noise
        self.innovation = 0.0
        self.kalman_gain = 0.0
    
    def predict(self):
        """Prediction step (constant velocity model)."""
        # x_k|k-1 = x_k-1|k-1
        self.P = self.P + self.Q
    
    def update(self, z: float):
        """Update step with measurement z."""
        # Innovation
        self.innovation = z - self.x
        
        # Innovation covariance
        S = self.P + self.R
        
        # Kalman gain
        self.kalman_gain = self.P / S
        
        # Update state
        self.x = self.x + self.kalman_gain * self.innovation
        
        # Update covariance
        self.P = (1 - self.kalman_gain) * self.P
    
    def get_state(self):
        return self.x


# =============================================================================
# ENHANCED DOS ATTACK INJECTION
# =============================================================================
def inject_dos_attack(
    packet_status: Dict[int, str],
    attack_targets: List[int],
    attack_window: Tuple[int, int],
    policy: str,
    config: Config,
    leader_pmus: List[int] = None,
    follower_pmus: List[int] = None,
    t: int = 0
):
    """
    ENHANCED: Inject DoS attacks with multiple policies including multi-phase and leader-targeted.
    
    Args:
        packet_status: dict mapping bus -> 'received'/'dropped'/'delayed'
        attack_targets: list of buses under attack
        attack_window: (start, end) timesteps
        policy: attack policy name
        config: configuration object
        leader_pmus: list of leader PMUs (NEW)
        follower_pmus: list of follower PMUs (NEW)
        t: current timestep (NEW - for multi-phase)
    """
    attack_start, attack_end = attack_window
    
    if not (attack_start <= t < attack_end):
        return
    
    policy_params = config.ATTACK_POLICIES[policy]
    
    # NEW: Multi-phase DDoS
    if policy == "multiphase_ddos":
        phases = policy_params["phases"]
        time_in_attack = t - attack_start
        
        # Determine current phase
        cumulative_duration = 0
        current_phase = None
        for phase in phases:
            if time_in_attack < cumulative_duration + phase["duration"]:
                current_phase = phase
                break
            cumulative_duration += phase["duration"]
        
        if current_phase is None:
            current_phase = phases[-1]  # Default to last phase
        
        drop_p = current_phase["drop_p"]
        
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"
    
    # NEW: Leader-targeted attack
    elif policy == "leader_targeted":
        leader_drop_p = policy_params["leader_drop_p"]
        follower_drop_p = policy_params["follower_drop_p"]
        
        for bus in attack_targets:
            if bus in leader_pmus:
                drop_p = leader_drop_p
            else:
                drop_p = follower_drop_p
            
            if random.random() < drop_p:
                packet_status[bus] = "dropped"
    
    # Original policies
    elif policy == "random":
        drop_p = policy_params["drop_p"]
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"
    
    elif policy == "burst":
        burst_p = policy_params["burst_p"]
        burst_len = policy_params["burst_len"]
        
        for bus in attack_targets:
            if random.random() < burst_p:
                # Start a burst (simplified - just drop this one)
                packet_status[bus] = "dropped"
    
    elif policy == "hold":
        drop_p = policy_params["drop_p"]
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "dropped"
    
    elif policy == "delay":
        drop_p = policy_params["drop_p"]
        for bus in attack_targets:
            if random.random() < drop_p:
                packet_status[bus] = "delayed"


# NEW: Physical fault injection for hybrid attacks
def inject_physical_fault(net, fault_config, t):
    """
    Inject physical fault (line trip) during cyber attack.
    
    Args:
        net: pandapower network
        fault_config: dict with line_idx, start_offset, duration
        t: current timestep
    """
    if fault_config is None:
        return False
    
    line_idx = fault_config["line_idx"]
    start = fault_config["start_offset"]
    end = start + fault_config["duration"]
    
    # Check if line index is valid
    if line_idx >= len(net.line):
        return False
    
    if start <= t < end:
        net.line.at[line_idx, 'in_service'] = False
        return True
    elif t >= end:
        net.line.at[line_idx, 'in_service'] = True
        return False
    
    return False


# =============================================================================
# NEW: FREQUENCY AND ROTOR DYNAMICS FEATURES
# =============================================================================
def compute_frequency_features(V_ang_series, dt=1.0):
    """
    Compute frequency deviations from voltage angle time series.
    f(t) ≈ f_nominal + (1/2π) * dθ/dt
    
    Args:
        V_ang_series: array of voltage angles (degrees)
        dt: time step (seconds)
    
    Returns:
        dict of frequency-based features
    """
    if len(V_ang_series) < 2:
        return {
            "freq_mean": 60.0,
            "freq_std": 0.0,
            "freq_deviation": 0.0,
            "rocof": 0.0,
            "freq_swing_detected": 0
        }
    
    # Convert to radians
    V_ang_rad = np.deg2rad(V_ang_series)
    
    # Compute frequency from angle derivative
    dtheta_dt = np.diff(V_ang_rad) / dt
    frequency = 60.0 + (1.0 / (2 * np.pi)) * dtheta_dt
    
    # Features
    freq_mean = np.mean(frequency)
    freq_std = np.std(frequency)
    freq_deviation = np.abs(frequency - 60.0).mean()
    rocof = np.abs(np.diff(frequency)).mean() if len(frequency) > 1 else 0.0
    
    # Swing detection (frequency deviation > 0.5 Hz)
    freq_swing_detected = int(np.any(np.abs(frequency - 60.0) > 0.5))
    
    return {
        "freq_mean": freq_mean,
        "freq_std": freq_std,
        "freq_deviation": freq_deviation,
        "rocof": rocof,
        "freq_swing_detected": freq_swing_detected
    }


def compute_interbus_dynamics(neighbor_angles, window_size=20):
    """
    Compute inter-bus angle differences and rates.
    
    Args:
        neighbor_angles: list of angle time series from neighbors
    
    Returns:
        dict of inter-bus dynamics features
    """
    if not neighbor_angles or len(neighbor_angles) == 0:
        return {
            "interbus_angle_diff_mean": 0.0,
            "interbus_angle_diff_std": 0.0,
            "interbus_angle_rate_mean": 0.0,
            "interbus_swing_detected": 0
        }
    
    angle_diffs = []
    angle_rates = []
    
    for neighbor_angle_series in neighbor_angles:
        if len(neighbor_angle_series) < 2:
            continue
        
        # Absolute angle differences
        abs_diffs = np.abs(neighbor_angle_series)
        angle_diffs.append(np.mean(abs_diffs))
        
        # Rate of change
        diff_rate = np.abs(np.diff(abs_diffs))
        if len(diff_rate) > 0:
            angle_rates.append(np.mean(diff_rate))
    
    if len(angle_diffs) == 0:
        return {
            "interbus_angle_diff_mean": 0.0,
            "interbus_angle_diff_std": 0.0,
            "interbus_angle_rate_mean": 0.0,
            "interbus_swing_detected": 0
        }
    
    # Swing detection (angle diff > 20 degrees)
    swing_detected = int(np.max(angle_diffs) > 20.0)
    
    return {
        "interbus_angle_diff_mean": np.mean(angle_diffs),
        "interbus_angle_diff_std": np.std(angle_diffs) if len(angle_diffs) > 1 else 0.0,
        "interbus_angle_rate_mean": np.mean(angle_rates) if len(angle_rates) > 0 else 0.0,
        "interbus_swing_detected": swing_detected
    }


# =============================================================================
# NEW: NETWORK-LEVEL COMMUNICATION METRICS
# =============================================================================
def compute_network_features(packet_status_window, timestamps):
    """
    Compute network-level communication quality metrics.
    
    Args:
        packet_status_window: list of packet statuses over window
        timestamps: list of timestamps
    
    Returns:
        dict of network features
    """
    # Packet interarrival time (IAT) statistics
    arrivals = [t for t, status in zip(timestamps, packet_status_window) if status == 'received']
    
    if len(arrivals) > 1:
        iat = np.diff(arrivals)
        iat_mean = np.mean(iat)
        iat_std = np.std(iat)
        iat_jitter = iat_std / iat_mean if iat_mean > 0 else 0
    else:
        iat_mean = 0.0
        iat_std = 0.0
        iat_jitter = 0.0
    
    # Throughput
    expected_packets = len(packet_status_window)
    received_packets = len(arrivals)
    throughput = received_packets / expected_packets if expected_packets > 0 else 0.0
    
    # Latency spikes (for delayed packets)
    delayed_count = sum(1 for status in packet_status_window if status == 'delayed')
    latency_spike_ratio = delayed_count / expected_packets if expected_packets > 0 else 0.0
    
    # Consecutive loss
    max_consecutive_loss = 0
    current_loss_streak = 0
    for status in packet_status_window:
        if status == 'dropped':
            current_loss_streak += 1
            max_consecutive_loss = max(max_consecutive_loss, current_loss_streak)
        else:
            current_loss_streak = 0
    
    return {
        "iat_mean": iat_mean,
        "iat_std": iat_std,
        "iat_jitter": iat_jitter,
        "throughput": throughput,
        "latency_spike_ratio": latency_spike_ratio,
        "max_consecutive_loss": max_consecutive_loss
    }


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================
def compute_features_for_window(
    window_data: List[Dict],
    window_start: int,
    window_end: int,
    bus: int,
    neighbors: List[int],
    community_buses: List[int],
    config: Config,
    centrality_metrics: pd.DataFrame = None,  # NEW
    community_centers: Dict = None  # NEW
) -> Dict:
    """
    ENHANCED: Compute multi-layer features from a sliding window.
    
    NEW FEATURES:
    - Frequency deviation and rate of change (ROCOF)
    - Inter-bus angle dynamics
    - Network-level communication metrics
    """
    
    # IMPROVEMENT 1: Early exit for empty/invalid window
    if not window_data or len(window_data) == 0:
        return _get_zero_features(config)  # Return all zeros
    
    features = {}
    
    # Extract measurements from window (use numpy for efficiency)
    V_mag_obs = []
    V_ang_obs = []
    packet_status_window = []
    timestamps = []
    innov_V_mag = []
    innov_V_ang = []
    
    # Neighbor measurements for correlation
    neighbor_V_mag_dict = {n: [] for n in neighbors}
    neighbor_V_ang_dict = {n: [] for n in neighbors}
    
    # IMPROVEMENT 2: Separate counters for different packet statuses
    n_received = 0
    n_dropped = 0
    n_delayed = 0
    
    for t_idx, data in enumerate(window_data):
        t = window_start + t_idx
        timestamps.append(t)
        
        status = data.get("status", "unknown")  # IMPROVEMENT 3: Handle missing status
        packet_status_window.append(status)
        
        # Count packet statuses
        if status == "received":
            n_received += 1
        elif status == "dropped":
            n_dropped += 1
        elif status == "delayed":
            n_delayed += 1
        
        if status == "received":
            V_mag_obs.append(data["V_mag"])
            V_ang_obs.append(data["V_ang"])
            innov_V_mag.append(data.get("innov_V_mag", 0.0))
            innov_V_ang.append(data.get("innov_V_ang", 0.0))
            
            # IMPROVEMENT 4: More robust neighbor data collection
            neighbor_data = data.get("neighbor_data", {})
            for n in neighbors:
                if n in neighbor_data:
                    neighbor_V_mag_dict[n].append(neighbor_data[n]["V_mag"])
                    neighbor_V_ang_dict[n].append(neighbor_data[n]["V_ang"])
    
    # IMPROVEMENT 5: Add packet status distribution features
    window_len = len(window_data)
    features["n_received"] = n_received
    features["n_dropped"] = n_dropped
    features["n_delayed"] = n_delayed
    features["received_ratio"] = n_received / window_len if window_len > 0 else 0.0
    features["dropped_ratio"] = n_dropped / window_len if window_len > 0 else 0.0
    features["delayed_ratio"] = n_delayed / window_len if window_len > 0 else 0.0
    
    # IMPROVEMENT 6: Convert to numpy for vectorized operations
    V_mag_obs = np.array(V_mag_obs) if V_mag_obs else np.array([])
    V_ang_obs = np.array(V_ang_obs) if V_ang_obs else np.array([])
    innov_V_mag = np.array(innov_V_mag) if innov_V_mag else np.array([])
    innov_V_ang = np.array(innov_V_ang) if innov_V_ang else np.array([])
    
# =========================================================================
    # 1. AVAILABILITY FEATURES
    # =========================================================================
    features["na_ratio"] = 1.0 - (n_received / len(window_data)) if len(window_data) > 0 else 0.0
    
    # Gap statistics
    gaps = []
    current_gap = 0
    for status in packet_status_window:
        if status != "received":
            current_gap += 1
        else:
            if current_gap > 0:
                gaps.append(current_gap)
            current_gap = 0
    if current_gap > 0:
        gaps.append(current_gap)
    
    features["max_gap"] = max(gaps) if gaps else 0
    features["mean_gap"] = np.mean(gaps) if gaps else 0.0
    features["n_gaps"] = len(gaps)
    
    # Interarrival time (IAT)
    if n_received > 1:
        arrival_times = [i for i, status in enumerate(packet_status_window) if status == "received"]
        iats = np.diff(arrival_times)
        features["iat_mean"] = np.mean(iats)
        features["iat_std"] = np.std(iats)
        features["iat_max"] = np.max(iats)
    else:
        features["iat_mean"] = 0.0
        features["iat_std"] = 0.0
        features["iat_max"] = 0.0
    
    # NEW: Network-level features
    network_features = compute_network_features(packet_status_window, timestamps)
    features.update(network_features)
    
    # ==== ADD THIS NEW SECTION BELOW ====
    # NEW: ENHANCED DoS-SPECIFIC FEATURES (CRITICAL FOR DETECTION)
    
    # 1. Consecutive drops (very strong DoS signal)
    max_consecutive_drops = 0
    current_streak = 0
    for status in packet_status_window:
        if status == "dropped":
            current_streak += 1
            max_consecutive_drops = max(max_consecutive_drops, current_streak)
        else:
            current_streak = 0
    features["max_consecutive_drops"] = max_consecutive_drops
    features["consecutive_drop_ratio"] = max_consecutive_drops / len(packet_status_window) if len(packet_status_window) > 0 else 0.0
    
    # 2. Drop clustering (attacks have clustered drops)
    drop_indices = [i for i, s in enumerate(packet_status_window) if s == "dropped"]
    if len(drop_indices) > 1:
        drop_gaps = np.diff(drop_indices)
        features["drop_gap_mean"] = np.mean(drop_gaps)
        features["drop_gap_std"] = np.std(drop_gaps)
        features["drop_clustering_score"] = 1.0 / (np.mean(drop_gaps) + 1)
    else:
        features["drop_gap_mean"] = 0.0
        features["drop_gap_std"] = 0.0
        features["drop_clustering_score"] = 0.0
    
    # 3. Packet loss rate (direct signal)
    features["packet_loss_rate"] = n_dropped / len(packet_status_window) if len(packet_status_window) > 0 else 0.0
    
    # 4. Burst detection
    burst_detected = 1 if max_consecutive_drops >= 5 else 0
    features["burst_detected"] = burst_detected
    
    # 5. Drop percentage in sliding sub-windows (detect gradual attacks)
    sub_window_size = 5
    max_subwindow_loss = 0.0
    for i in range(len(packet_status_window) - sub_window_size + 1):
        sub_window = packet_status_window[i:i+sub_window_size]
        loss_rate = sum(1 for s in sub_window if s == "dropped") / sub_window_size
        max_subwindow_loss = max(max_subwindow_loss, loss_rate)
    features["max_subwindow_loss_rate"] = max_subwindow_loss
    
    # =========================================================================
    # 2. SHAPE & STALENESS FEATURES
    # =========================================================================
    if n_received >= 2:
        # Derivatives
        dV_mag = np.abs(np.diff(V_mag_obs))
        dV_ang = np.abs(np.diff(V_ang_obs))
        
        features["dV_mag_mean"] = np.mean(dV_mag)
        features["dV_mag_max"] = np.max(dV_mag)
        features["dV_ang_mean"] = np.mean(dV_ang)
        features["dV_ang_max"] = np.max(dV_ang)
        
        # Staleness (consecutive identical values)
        unique_ratio = len(np.unique(V_mag_obs)) / len(V_mag_obs)
        features["staleness_ratio"] = 1.0 - unique_ratio
        
        # Residuals (deviation from mean)
        V_mag_mean = np.mean(V_mag_obs)
        V_ang_mean = np.mean(V_ang_obs)
        features["residual_V_mag"] = np.std(V_mag_obs)
        features["residual_V_ang"] = np.std(V_ang_obs)
    else:
        features["dV_mag_mean"] = 0.0
        features["dV_mag_max"] = 0.0
        features["dV_ang_mean"] = 0.0
        features["dV_ang_max"] = 0.0
        features["staleness_ratio"] = 0.0
        features["residual_V_mag"] = 0.0
        features["residual_V_ang"] = 0.0
    
    # =========================================================================
    # 3. NEW: FREQUENCY & ROTOR DYNAMICS FEATURES
    # =========================================================================
    if len(V_ang_obs) >= 2:
        freq_features = compute_frequency_features(V_ang_obs, dt=config.DT)
        features.update(freq_features)
    else:
        features.update({
            "freq_mean": 60.0,
            "freq_std": 0.0,
            "freq_deviation": 0.0,
            "rocof": 0.0,
            "freq_swing_detected": 0
        })
    
    # =========================================================================
    # 4. PHYSICS-BASED FEATURES (Kalman innovations)
    # =========================================================================
    if len(innov_V_mag) > 0:
        features["innov_V_mag_mean"] = np.mean(np.abs(innov_V_mag))
        features["innov_V_mag_std"] = np.std(innov_V_mag)
        features["innov_V_ang_mean"] = np.mean(np.abs(innov_V_ang))
        features["innov_V_ang_std"] = np.std(innov_V_ang)
    else:
        features["innov_V_mag_mean"] = 0.0
        features["innov_V_mag_std"] = 0.0
        features["innov_V_ang_mean"] = 0.0
        features["innov_V_ang_std"] = 0.0
    
    # =========================================================================
    # 5. CORRELATION FEATURES (with neighbors)
    # =========================================================================
    if n_received >= 3:
        correlations_mag = []
        correlations_ang = []
        angle_diffs_from_neighbors = []
        
        for n in neighbors:
            n_vals_mag = neighbor_V_mag_dict[n]
            n_vals_ang = neighbor_V_ang_dict[n]
            
            # Match lengths
            min_len = min(len(V_mag_obs), len(n_vals_mag))
            if min_len >= 3:
                corr_mag = np.corrcoef(V_mag_obs[:min_len], n_vals_mag[:min_len])[0, 1]
                corr_ang = np.corrcoef(V_ang_obs[:min_len], n_vals_ang[:min_len])[0, 1]
                
                if not np.isnan(corr_mag):
                    correlations_mag.append(corr_mag)
                if not np.isnan(corr_ang):
                    correlations_ang.append(corr_ang)
                
                # Angle differences
                angle_diff = np.array(V_ang_obs[:min_len]) - np.array(n_vals_ang[:min_len])
                angle_diffs_from_neighbors.append(angle_diff)
        
        if correlations_mag:
            features["corr_mag_mean"] = np.mean(correlations_mag)
            features["corr_mag_std"] = np.std(correlations_mag)
        else:
            features["corr_mag_mean"] = 0.0
            features["corr_mag_std"] = 0.0
        
        if correlations_ang:
            features["corr_ang_mean"] = np.mean(correlations_ang)
            features["corr_ang_std"] = np.std(correlations_ang)
        else:
            features["corr_ang_mean"] = 0.0
            features["corr_ang_std"] = 0.0
        
        # NEW: Inter-bus dynamics
        if angle_diffs_from_neighbors:
            interbus_features = compute_interbus_dynamics(angle_diffs_from_neighbors, window_size=len(window_data))
            features.update(interbus_features)
        else:
            features.update({
                "interbus_angle_diff_mean": 0.0,
                "interbus_angle_diff_std": 0.0,
                "interbus_angle_rate_mean": 0.0,
                "interbus_swing_detected": 0
            })
    else:
        features["corr_mag_mean"] = 0.0
        features["corr_mag_std"] = 0.0
        features["corr_ang_mean"] = 0.0
        features["corr_ang_std"] = 0.0
        features.update({
            "interbus_angle_diff_mean": 0.0,
            "interbus_angle_diff_std": 0.0,
            "interbus_angle_rate_mean": 0.0,
            "interbus_swing_detected": 0
        })
    
    # =========================================================================
    # 6. TOPOLOGY-AWARE FEATURES
    # =========================================================================
    # Community-level statistics (not implemented in detail here)
    features["n_neighbors"] = len(neighbors)
    
    # =========================================================================
    # 7. NEW: COMMUNITY-BASED FEATURES
    # =========================================================================
    # These will be added if centrality_metrics is passed as an argument
    # For now, we'll add placeholder logic
    
    # Note: You'll need to pass centrality_metrics and community_centers to this function
    # For now, just add the bus and community info (already exist in row)
    features["bus_id"] = bus
    features["community_id"] = bus_to_community.get(bus, -1)

    return features


# =============================================================================
# DATASET GENERATION
# =============================================================================
def generate_dataset(
    net,
    pmu_buses: List[int],
    communities: Dict,
    bus_to_community: Dict,
    load_P_profiles: Dict,
    load_Q_profiles: Dict,
    config: Config
):
    """
    ENHANCED: Generate dataset with DoS attacks and extract features.
    """
    T = config.T
    window_size = config.WINDOW_SIZE
    step_size = config.STEP_SIZE
    
    # NEW: Identify leader and follower PMUs
    leader_pmus, follower_pmus = identify_leader_pmus(net, pmu_buses)
    
    # Network topology for neighbors
    G = top.create_nxgraph(net, respect_switches=True)
    pmu_neighbors = {bus: [n for n in G.neighbors(bus) if n in pmu_buses] for bus in pmu_buses}
    
    # Initialize Kalman filters for each PMU
    kf_V_mag = {bus: KalmanFilter1D(1.0, config.KF_P0, config.KF_Q_VMAG, config.KF_R_VMAG) for bus in pmu_buses}
    kf_V_ang = {bus: KalmanFilter1D(0.0, config.KF_P0, config.KF_Q_VANG, config.KF_R_VANG) for bus in pmu_buses}
    
    # Data storage
    time_series_data = {bus: [] for bus in pmu_buses}
    
    # Attack setup
    attack_policies = list(config.ATTACK_POLICIES.keys())
    
    # Select attack targets and policies
    attack_targets_per_window = {}
    
    # NEW: Process attack windows from config (no more manual policy_assignment list)
    for attack_config in config.ATTACK_WINDOWS_CONFIG:
        attack_start, attack_end = attack_config["window"]
        policy = attack_config["policy"]
        split = attack_config["split"]
        
        # Randomly select targets for this window
        targets = random.sample(pmu_buses, min(config.N_ATTACK_TARGETS, len(pmu_buses)))
        
        attack_targets_per_window[(attack_start, attack_end)] = {
            "targets": targets,
            "policy": policy,
            "split": split  # Store for reference
        }
    
    print(f"[ATTACK] Configured {len(attack_targets_per_window)} attack windows")
    
    # Count by split
    train_count = sum(1 for info in attack_targets_per_window.values() if info["split"] == "train")
    test_count = sum(1 for info in attack_targets_per_window.values() if info["split"] == "test")
    print(f"  Training windows: {train_count}")
    print(f"  Test windows: {test_count}")
    
    # Show all windows with details
    for (start, end), info in attack_targets_per_window.items():
        duration = end - start
        print(f"  Window [{start:4d}-{end:4d}] ({duration:2d}s): Policy={info['policy']:20s} Split={info['split']:5s} Targets={len(info['targets'])}")
    
    # Check multiphase coverage
    multiphase_windows = [(s, e) for (s, e), info in attack_targets_per_window.items() if info["policy"] == "multiphase_ddos"]
    print(f"\n[MULTIPHASE VALIDATION]")
    for start, end in multiphase_windows:
        duration = end - start
        required = sum(phase["duration"] for phase in config.ATTACK_POLICIES["multiphase_ddos"]["phases"])
        status = "✓ COMPLETE" if duration >= required else f"✗ INCOMPLETE ({duration}s < {required}s)"
        print(f"  Window [{start}-{end}] ({duration}s): {status}")
    
    # NEW: Hybrid attack configuration
    hybrid_fault_active = False
    if config.HYBRID_ATTACKS_ENABLED:
        cyber_start, cyber_end = config.HYBRID_ATTACK_CONFIG["cyber_window"]
        physical_fault_config = config.HYBRID_ATTACK_CONFIG["physical_fault"]
        physical_fault_config["start_offset"] = cyber_start + physical_fault_config["start_offset"]
        print(f"\n[HYBRID] Cyber attack [{cyber_start}-{cyber_end}] with physical fault at t={physical_fault_config['start_offset']}")
    else:
        physical_fault_config = None
    
    # Time-stepping simulation
    print(f"[SIM] Starting time-stepping simulation (T={T})...")
    
    for t in range(T):
        # Update loads
        for load_idx in range(len(net.load)):
            net.load.at[load_idx, "p_mw"] = load_P_profiles[load_idx][t]
            net.load.at[load_idx, "q_mvar"] = load_Q_profiles[load_idx][t]
        
        # NEW: Inject physical fault if hybrid attack is enabled
        if physical_fault_config:
            fault_active = inject_physical_fault(net, physical_fault_config, t)
            if fault_active and not hybrid_fault_active:
                print(f"[HYBRID] Physical fault activated at t={t}")
                hybrid_fault_active = True
            elif not fault_active and hybrid_fault_active:
                print(f"[HYBRID] Physical fault cleared at t={t}")
                hybrid_fault_active = False
        
        # Run power flow
        try:
            pp.runpp(net, calculate_voltage_angles=True, numba=False)
            converged = True
        except:
            converged = False
        
        if not converged:
            # Use previous values if power flow fails
            pass
        
        # Generate PMU measurements
        packet_status = {bus: "received" for bus in pmu_buses}
        
        # Background benign glitches
        for bus in pmu_buses:
            if random.random() < config.BG_DROP_PROB:
                packet_status[bus] = "dropped"
        
        # Inject DoS attacks
        for (attack_start, attack_end), attack_info in attack_targets_per_window.items():
            targets = attack_info["targets"]
            policy = attack_info["policy"]
            inject_dos_attack(
                packet_status=packet_status,
                attack_targets=targets,
                attack_window=(attack_start, attack_end),
                policy=policy,
                config=config,
                leader_pmus=leader_pmus,
                follower_pmus=follower_pmus,
                t=t
            )
        
        # Process each PMU
        for bus in pmu_buses:
            # Get ground truth
            if converged:
                V_mag_true = net.res_bus.at[bus, "vm_pu"]
                V_ang_true = net.res_bus.at[bus, "va_degree"]
            else:
                # Use last known values
                if len(time_series_data[bus]) > 0:
                    V_mag_true = time_series_data[bus][-1].get("V_mag_true", 1.0)
                    V_ang_true = time_series_data[bus][-1].get("V_ang_true", 0.0)
                else:
                    V_mag_true = 1.0
                    V_ang_true = 0.0
            
            # Add measurement noise
            V_mag_meas = V_mag_true + np.random.normal(0, config.PMU_SIGMA_VMAG_PU)
            V_ang_meas = V_ang_true + np.random.normal(0, config.PMU_SIGMA_VANG_DEG)
            
            # Kalman filter prediction
            kf_V_mag[bus].predict()
            kf_V_ang[bus].predict()
            
            # Process based on packet status
            if packet_status[bus] == "received":
                # Update Kalman filter
                kf_V_mag[bus].update(V_mag_meas)
                kf_V_ang[bus].update(V_ang_meas)
                
                V_mag_est = kf_V_mag[bus].get_state()
                V_ang_est = kf_V_ang[bus].get_state()
                innov_V_mag = kf_V_mag[bus].innovation
                innov_V_ang = kf_V_ang[bus].innovation
            else:
                # Packet dropped/delayed - use prediction only
                V_mag_est = kf_V_mag[bus].get_state()
                V_ang_est = kf_V_ang[bus].get_state()
                innov_V_mag = 0.0
                innov_V_ang = 0.0
            
            # Collect neighbor data
            neighbor_data = {}
            for neighbor_bus in pmu_neighbors[bus]:
                if packet_status[neighbor_bus] == "received":
                    if converged:
                        n_V_mag = net.res_bus.at[neighbor_bus, "vm_pu"]
                        n_V_ang = net.res_bus.at[neighbor_bus, "va_degree"]
                    else:
                        n_V_mag = 1.0
                        n_V_ang = 0.0
                    
                    neighbor_data[neighbor_bus] = {
                        "V_mag": n_V_mag + np.random.normal(0, config.PMU_SIGMA_VMAG_PU),
                        "V_ang": n_V_ang + np.random.normal(0, config.PMU_SIGMA_VANG_DEG)
                    }
            
            # Store data
            time_series_data[bus].append({
                "t": t,
                "status": packet_status[bus],
                "V_mag_true": V_mag_true,
                "V_ang_true": V_ang_true,
                "V_mag": V_mag_meas if packet_status[bus] == "received" else V_mag_est,
                "V_ang": V_ang_meas if packet_status[bus] == "received" else V_ang_est,
                "innov_V_mag": innov_V_mag,
                "innov_V_ang": innov_V_ang,
                "neighbor_data": neighbor_data
            })
        
        if (t + 1) % 100 == 0:
            print(f"  Progress: {t+1}/{T} timesteps")
    
    print(f"[SIM] Simulation complete")
    
    # Feature extraction with sliding windows
    print(f"[FEATURE] Extracting features with sliding windows...")
    
    rows = []
    window_idx = 0
    
    for start in range(0, T - window_size + 1, step_size):
        end = start + window_size
        
        # Determine label for this window
        label = 0
        attack_type = "benign"
        
        for (attack_start, attack_end), attack_info in attack_targets_per_window.items():
            overlap_start = max(start, attack_start)
            overlap_end = min(end, attack_end)
            overlap_len = max(0, overlap_end - overlap_start)
            
            if overlap_len >= config.MIN_POS_IN_WINDOW:
                label = 1
                attack_type = attack_info["policy"]
                break
        
        # Extract features for each PMU
        for bus in pmu_buses:
            # IMPROVEMENT: During attack windows, prioritize attacked buses
            is_attack_window = False
            is_targeted = False
            
            for (attack_start, attack_end), attack_info in attack_targets_per_window.items():
                overlap_start = max(start, attack_start)
                overlap_end = min(end, attack_end)
                if overlap_end > overlap_start:
                    is_attack_window = True
                    if bus in attack_info["targets"]:
                        is_targeted = True
                        break
            
            # Skip non-targeted buses during attack windows (reduces noise)
            if is_attack_window and not is_targeted:
                continue  # Focus on attacked buses only
            
            window_data = time_series_data[bus][start:end]
            neighbors = pmu_neighbors[bus]
            community = bus_to_community.get(bus, -1)
            community_buses = communities.get(community, [])
            
            features = compute_features_for_window(
                window_data=window_data,
                window_start=start,
                window_end=end,
                bus=bus,
                neighbors=neighbors,
                community_buses=community_buses,
                config=config
            )
            
            row = {
                "window_index": window_idx,
                "window_start": start,
                "window_end": end,
                "bus": bus,
                "community": community,
                "label": label,
                "attack_type": attack_type,
                **features
            }
            rows.append(row)
        
        window_idx += 1
    
    df = pd.DataFrame(rows)
    
    print(f"[FEATURE] Extracted {len(df)} samples from {window_idx} windows")
    print(f"  Positive samples: {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"  Attack type distribution:")
    for attack_type in df["attack_type"].unique():
        count = (df["attack_type"] == attack_type).sum()
        print(f"    {attack_type}: {count}")
    
    return df


# =============================================================================
# MODEL TRAINING
# =============================================================================
def train_isolation_forest(df_train, feature_cols, config):
    """Train unsupervised Isolation Forest."""
    print(f"[TRAIN] Isolation Forest (unsupervised)")
    
    X_train = df_train[feature_cols].values
    
    model = IsolationForest(
        contamination=config.IFOREST_CONTAMINATION,
        random_state=config.SEED,
        n_jobs=-1
    )
    model.fit(X_train)
    
    print(f"  Fitted on {len(X_train)} samples")
    return model


def train_binary_classifier(df_train, feature_cols, config):
    """Train supervised binary classifier."""
    print(f"[TRAIN] Binary Classifier (HistGradientBoosting)")
    
    X_train = df_train[feature_cols].values
    y_train = df_train["label"].values
    
    # NEW: Compute class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    # Convert to dict format {0: weight_for_0, 1: weight_for_1}
    weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    print(f"  Class weights: {weight_dict}")  # Show the weights
    
    model = HistGradientBoostingClassifier(
        max_iter=100,
        random_state=config.SEED,
        class_weight=weight_dict  # NEW: Add class weights
    )
    model.fit(X_train, y_train)
    
    print(f"  Fitted on {len(X_train)} samples")
    print(f"  Positive samples: {y_train.sum()}")
    return model


def train_multiclass_classifier(df_train, feature_cols, config):
    """Train supervised multi-class classifier for attack type detection."""
    print(f"[TRAIN] Multi-Class Classifier (Random Forest)")
    
    X_train = df_train[feature_cols].values
    
    # Encode attack types
    attack_types = df_train["attack_type"].values
    unique_types = sorted(df_train["attack_type"].unique())
    attack_type_to_int = {t: i for i, t in enumerate(unique_types)}
    y_train = np.array([attack_type_to_int[t] for t in attack_types])
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=config.SEED,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    print(f"  Fitted on {len(X_train)} samples")
    print(f"  Classes: {unique_types}")
    
    # Store mapping
    model.attack_type_to_int = attack_type_to_int
    model.int_to_attack_type = {i: t for t, i in attack_type_to_int.items()}
    
    return model

def train_simple_dos_detector(df_train, config):
    """
    Train a simple model focused ONLY on DoS availability features.
    This is often more effective than complex multi-layer models.
    """
    print(f"[TRAIN] Simple DoS Detector (Decision Tree)")
    
    # Use ONLY availability/timing features - the most direct DoS signals
    dos_features = [
        'na_ratio', 'max_gap', 'mean_gap', 'n_gaps',
        'iat_mean', 'iat_std', 'iat_max',
        'throughput', 'latency_spike_ratio', 'max_consecutive_loss',
        'n_received', 'n_dropped', 'n_delayed',
        'received_ratio', 'dropped_ratio', 'delayed_ratio',
        # New powerful features
        'max_consecutive_drops', 'consecutive_drop_ratio',
        'packet_loss_rate', 'burst_detected', 
        'drop_clustering_score', 'drop_gap_mean', 'drop_gap_std',
        'max_subwindow_loss_rate'
    ]
    
    # Only use features that exist
    dos_features = [f for f in dos_features if f in df_train.columns]
    
    X_train = df_train[dos_features].values
    y_train = df_train["label"].values
    
    from sklearn.tree import DecisionTreeClassifier
    
    model_simple = DecisionTreeClassifier(
        max_depth=5,               # Simpler tree (less overfitting)
        min_samples_split=100,     # Require more samples to split
        min_samples_leaf=50,       # Larger leaves (less noise sensitivity)
        class_weight='balanced',   # Handle any remaining imbalance
        random_state=config.SEED
    )
    model_simple.fit(X_train, y_train)
    
    print(f"  Fitted on {len(X_train)} samples using {len(dos_features)} DoS-specific features")
    print(f"  Features used: {dos_features[:5]}... (and {len(dos_features)-5} more)")
    
    return model_simple, dos_features

# NEW: LSTM model training
def train_lstm_model(df_train, feature_cols, config):
    """
    Train LSTM-based sequence model for temporal DoS detection.
    Requires tensorflow/keras.
    """
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.optimizers import Adam
    except ImportError:
        print("[WARNING] TensorFlow not available. Skipping LSTM model.")
        return None
    
    print(f"[TRAIN] LSTM Sequence Model")
    
    # Reshape data: group by window_index
    windows = df_train.groupby('window_index')
    
    X_sequences = []
    y_sequences = []
    
    for window_idx, window_df in windows:
        # Take all PMUs in this window (should be consistent)
        X_window = window_df[feature_cols].values
        y_window = window_df["label"].values[0]  # Label is same for all PMUs in window
        
        X_sequences.append(X_window)
        y_sequences.append(y_window)
    
    # Pad sequences to same length (n_pmus)
    max_len = max(len(x) for x in X_sequences)
    X_padded = np.zeros((len(X_sequences), max_len, len(feature_cols)))
    
    for i, seq in enumerate(X_sequences):
        X_padded[i, :len(seq), :] = seq
    
    y_array = np.array(y_sequences)
    
    # Build LSTM model
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(max_len, len(feature_cols))),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    model.fit(
        X_padded, y_array,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    print(f"  LSTM model trained on {len(X_sequences)} sequences")
    return model


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate_binary_classifier(model, df_test, feature_cols, name="Binary Classifier"):
    """Evaluate binary classifier."""
    print(f"\n[EVAL] {name}")
    
    X_test = df_test[feature_cols].values
    y_test = df_test["label"].values
    
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Metrics
    auroc = roc_auc_score(y_test, y_pred_proba)
    auprc = average_precision_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # NEW: Add interpretable metrics
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"  AUROC:     {auroc:.4f}  {'✓' if auroc > 0.8 else '✗ (target: > 0.80)'}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1 Score:  {f1:.4f}  {'✓' if f1 > 0.75 else '✗ (target: > 0.75)'}")
    print(f"  Precision: {precision:.4f}  {'✓' if precision > 0.8 else '✗ (target: > 0.80)'}")
    print(f"  Recall:    {recall:.4f}  {'✓' if recall > 0.75 else '✗ (target: > 0.75)'}")
    print(f"\n  False Alarm Rate: {false_alarm_rate:.1%}  {'✓' if false_alarm_rate < 0.2 else '✗ (target: < 20%)'}")
    print(f"  Detection Rate:   {detection_rate:.1%}  {'✓' if detection_rate > 0.8 else '✗ (target: > 80%)'}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={tn:5d}  FP={fp:5d}")
    print(f"    FN={fn:5d}  TP={tp:5d}")
    
    return {
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
        "auroc": auroc,
        "auprc": auprc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }


def evaluate_multiclass_classifier(model, df_test, feature_cols):
    """Evaluate multi-class classifier."""
    print(f"\n[EVAL] Multi-Class Classifier")
    
    X_test = df_test[feature_cols].values
    attack_types = df_test["attack_type"].values
    
    # Check for unknown attack types in test set
    test_types = set(attack_types)
    train_types = set(model.attack_type_to_int.keys())
    unknown_types = test_types - train_types
    
    if unknown_types:
        print(f"[WARNING] Test set contains attack types not seen in training: {unknown_types}")
        print(f"  These samples will be excluded from multiclass evaluation.")
        print(f"  Training set had: {train_types}")
        
        # Filter out unknown types
        known_mask = np.array([t in train_types for t in attack_types])
        X_test = X_test[known_mask]
        attack_types = attack_types[known_mask]
        
        if len(X_test) == 0:
            print("[ERROR] No test samples with known attack types. Skipping multiclass evaluation.")
            return
    
    # Convert to integers
    y_test = np.array([model.attack_type_to_int[t] for t in attack_types])
    
    y_pred = model.predict(X_test)
    
    # Classification report
    print("\n" + classification_report(
        y_test, y_pred,
        target_names=[model.int_to_attack_type[i] for i in range(len(model.int_to_attack_type))]
    ))


# NEW: Detection latency metrics
def compute_detection_latency(df_test, y_pred):
    """
    Compute time-to-detect metrics: how quickly attacks are detected.
    """
    print(f"\n[EVAL] Detection Latency")
    
    # Create a copy of test set with predictions
    df_test_copy = df_test.copy().reset_index(drop=True)
    df_test_copy['pred'] = y_pred
    
    # Find attack windows
    attack_windows = df_test_copy[df_test_copy['label'] == 1]['window_index'].unique()
    
    latencies = []
    undetected = 0
    
    for attack_window_idx in attack_windows:
        # Get all samples in this window and later
        window_data = df_test_copy[df_test_copy['window_index'] >= attack_window_idx].copy()
        
        # Find first detection
        detected = window_data[window_data['pred'] == 1]
        
        if len(detected) > 0:
            # Use iloc for positional indexing
            first_detection_row = detected.iloc[0]
            attack_start_row = window_data.iloc[0]
            
            # Time difference
            attack_start_time = attack_start_row['window_start']
            detection_time = first_detection_row['window_start']
            latency = detection_time - attack_start_time
            
            latencies.append(latency)
        else:
            undetected += 1
    
    if latencies:
        print(f"  Mean detection latency: {np.mean(latencies):.2f} timesteps")
        print(f"  Median detection latency: {np.median(latencies):.2f} timesteps")
        print(f"  95th percentile: {np.percentile(latencies, 95):.2f} timesteps")
        print(f"  Undetected attacks: {undetected}/{len(attack_windows)}")
    else:
        print(f"  No attacks detected! Undetected: {undetected}/{len(attack_windows)}")
    
    return {
        "mean_latency": np.mean(latencies) if latencies else np.inf,
        "median_latency": np.median(latencies) if latencies else np.inf,
        "p95_latency": np.percentile(latencies, 95) if latencies else np.inf,
        "undetected": undetected
    }


def compute_localization_metrics(df_test, y_pred, attack_targets):
    """Compute per-PMU localization accuracy."""
    print(f"\n[EVAL] Attack Localization")
    
    # Create copy with reset index to align with y_pred
    df_test_copy = df_test.copy().reset_index(drop=True)
    df_test_copy["pred"] = y_pred
    
    # Per-bus predictions during attack windows
    attack_df = df_test_copy[df_test_copy["label"] == 1].copy()
    
    # Group by bus
    bus_results = attack_df.groupby("bus").agg({
        "pred": ["sum", "count"]
    })
    
    # Detection rate per bus
    bus_results["detection_rate"] = bus_results[("pred", "sum")] / bus_results[("pred", "count")]
    
    # Identify which buses are attack targets
    bus_results["is_target"] = bus_results.index.isin(attack_targets)
    
    # Metrics
    target_buses = bus_results[bus_results["is_target"]]
    non_target_buses = bus_results[~bus_results["is_target"]]
    
    print(f"  Attack targets: {len(attack_targets)}")
    print(f"  Mean detection rate (targets): {target_buses['detection_rate'].mean():.3f}")
    print(f"  Mean detection rate (non-targets): {non_target_buses['detection_rate'].mean():.3f}")


def compute_per_community_metrics(df_test, y_pred, communities):
    """Compute metrics per electrical community."""
    print(f"\n[EVAL] Per-Community Analysis")
    
    df_test_copy = df_test.copy().reset_index(drop=True)
    df_test_copy["pred"] = y_pred
    
    community_results = []
    
    for comm_id in sorted(communities.keys()):
        comm_df = df_test_copy[df_test_copy["community"] == comm_id]
        
        if len(comm_df) == 0:
            continue
        
        y_true = comm_df["label"].values
        y_pred_comm = comm_df["pred"].values
        
        if y_true.sum() > 0:
            f1 = f1_score(y_true, y_pred_comm)
            precision = precision_score(y_true, y_pred_comm, zero_division=0)
            recall = recall_score(y_true, y_pred_comm, zero_division=0)
            
            print(f"  Community {comm_id}: F1={f1:.3f}, Prec={precision:.3f}, Rec={recall:.3f}")
            
            community_results.append({
                "community": comm_id,
                "size": len(communities[comm_id]),
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "n_attacks": y_true.sum()
            })
    
    # Statistical analysis
    if len(community_results) > 0:
        f1_scores = [r["f1"] for r in community_results]
        print(f"\n  Community Performance Summary:")
        print(f"    Mean F1: {np.mean(f1_scores):.3f} (std={np.std(f1_scores):.3f})")
        print(f"    Best Community: {max(community_results, key=lambda x: x['f1'])['community']} (F1={max(f1_scores):.3f})")
        print(f"    Worst Community: {min(community_results, key=lambda x: x['f1'])['community']} (F1={min(f1_scores):.3f})")
        
        # Check if community structure helps detection
        f1_std = np.std(f1_scores)
        if f1_std < 0.05:
            print(f"  ✓ Consistent performance across communities (low variance)")
        elif f1_std < 0.15:
            print(f"  ○ Moderate variance - some communities harder to protect")
        else:
            print(f"  ✗ High variance - community structure may need refinement")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    config = Config()
    set_seed(config.SEED)
    
    hline("ENHANCED DoS DETECTION FOR IEEE 118-BUS SYSTEM")
    print("New features: Multi-phase DDoS, Leader-targeted attacks,")
    print("Frequency dynamics, Network metrics, Detection latency")
    print("IMPROVED: Fixed visualization with comprehensive topology views")
    
    # 1. Setup grid
    hline("1. Grid Setup")
    net, slack_bus, pv_buses, pq_buses = setup_ieee118_grid()
    
    # 2. PMU placement
    pmu_buses = select_pmu_buses(net, n_target=config.N_PMU_TARGET, strategy="hybrid")
    
    leader_pmus, follower_pmus = identify_leader_pmus(net, pmu_buses)
    
    # 3. Calculate centrality metrics FIRST
    hline("2a. Centrality Analysis")
    centrality_metrics = calculate_centrality_metrics(net)
    
    # Save centrality metrics
    centrality_metrics.to_csv(config.OUTPUT_DIR / "centrality_metrics.csv", index=False)
    print(f"[SAVE] Centrality metrics saved")
    
    # 3b. Identify communities (enhanced with impedance weighting)
    hline("2b. Enhanced Community Detection")
    communities, bus_to_community, community_centers = identify_communities(net, centrality_metrics)
    
    # 3c. Validate community quality
    community_metrics = validate_communities(net, communities, bus_to_community)
    
    # 3d. Identify critical buses for hierarchical detection
    critical_bus_info = identify_critical_buses(net, communities, bus_to_community)
    
    # 3e. Generate comprehensive visualizations
    hline("2. Topology Visualization")
    print("[VIZ] Generating improved topology visualizations...")
    print("      - Bus labels on all PMUs and critical buses")
    print("      - Multiple layout algorithms (Kamada-Kawai, Spring, Circular)")
    print("      - Connectivity heatmaps and regional zoom views")
    print("      - Comprehensive 6-panel dashboard")
    
    generate_all_improved_visualizations(
        net, pmu_buses, leader_pmus, communities,
        bus_to_community, critical_bus_info, config
    )
    
    print(f"[VIZ] All visualizations saved to {config.VIZ_DIR}")
    
    # 4. Generate load profiles
    hline("3. Load Profile Generation")
    load_P_profiles, load_Q_profiles = generate_load_profiles(net, config.T, seed=config.SEED)
    
    # 5. Generate dataset
    hline("4. Data Generation with DoS Attacks")
    df = generate_dataset(
            net=net,
            pmu_buses=pmu_buses,
            communities=communities,
            bus_to_community=bus_to_community,
            load_P_profiles=load_P_profiles,
            load_Q_profiles=load_Q_profiles,
            config=config
        )
    
    # 5b. Add hierarchical detection features for critical buses
    df = add_hierarchical_detection_features(df, critical_bus_info)
    
    # NEW: Add diagnostic prints to check feature quality
    print(f"\n[DIAGNOSTIC] Feature Quality Check:")
    print(f"  Positive sample ratio: {df['label'].mean()*100:.1f}% (target: 30-50%)")
    
    benign_samples = df[df['label'] == 0]
    attack_samples = df[df['label'] == 1]
    
    if len(benign_samples) > 0 and len(attack_samples) > 0:
        print(f"\n  NA Ratio (packet loss):")
        print(f"    Benign: {benign_samples['na_ratio'].mean():.3f}")
        print(f"    Attack: {attack_samples['na_ratio'].mean():.3f}")
        print(f"    Separation: {abs(attack_samples['na_ratio'].mean() - benign_samples['na_ratio'].mean()):.3f} (want > 0.1)")
        
        print(f"\n  Throughput:")
        print(f"    Benign: {benign_samples['throughput'].mean():.3f}")
        print(f"    Attack: {attack_samples['throughput'].mean():.3f}")
        print(f"    Separation: {abs(attack_samples['throughput'].mean() - benign_samples['throughput'].mean()):.3f} (want > 0.1)")
        
        print(f"\n  Max Gap:")
        print(f"    Benign: {benign_samples['max_gap'].mean():.2f}")
        print(f"    Attack: {attack_samples['max_gap'].mean():.2f}")
        print(f"    Separation: {abs(attack_samples['max_gap'].mean() - benign_samples['max_gap'].mean()):.2f} (want > 2.0)")
    
    # Save dataset
    output_path = config.OUTPUT_DIR / "dos_features_118bus_enhanced.csv"
    df.to_csv(output_path, index=False)
    print(f"\n[SAVE] Dataset saved to {output_path}")
    
    # 6. Prepare features
    hline("5. Feature Preparation")
    
    # Identify feature columns (exclude metadata)
    exclude_cols = {"window_index", "window_start", "window_end", "bus", "community", "label", "attack_type"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    print(f"[FEATURES] Total features: {len(feature_cols)}")
    print(f"  Availability/timing: {len([c for c in feature_cols if 'na_ratio' in c or 'gap' in c or 'iat' in c or 'consecutive' in c or 'packet_loss' in c or 'burst' in c or 'clustering' in c or 'subwindow' in c])}")
    print(f"  Network metrics:     {len([c for c in feature_cols if 'throughput' in c or 'jitter' in c])}")
    print(f"  Frequency dynamics:  {len([c for c in feature_cols if 'freq' in c or 'rocof' in c])}")
    print(f"  Inter-bus dynamics:  {len([c for c in feature_cols if 'interbus' in c])}")
    print(f"  Physics/innovation:  {len([c for c in feature_cols if 'innov' in c or 'update' in c])}")
    print(f"  Correlation:         {len([c for c in feature_cols if 'corr' in c or 'angle_diff' in c])}")
    print(f"  Hierarchical (critical bus): {len([c for c in feature_cols if 'is_' in c])}")
    
    # 7. Train/test split (time-based)
    hline("6. Train/Test Split")
    
    n_windows = df["window_index"].nunique()
    split_window = int(0.6 * n_windows)
    
    train_mask = df["window_index"] < split_window
    test_mask = ~train_mask
    
    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()
    
    print(f"Train: {len(df_train)} samples ({df_train['label'].sum()} positive)")
    print(f"Test:  {len(df_test)} samples ({df_test['label'].sum()} positive)")
    
    # 8. Scale features
    df_train_unscaled = df_train.copy()
    df_test_unscaled = df_test.copy()
    
    scaler = StandardScaler()
    df_train[feature_cols] = scaler.fit_transform(df_train[feature_cols])
    df_test[feature_cols] = scaler.transform(df_test[feature_cols])
    
# 9. Train models
    hline("7. Model Training")
    
    # Isolation Forest (unsupervised)
    model_if = train_isolation_forest(df_train, feature_cols, config)
    
    # Binary classifier
    model_binary = train_binary_classifier(df_train, feature_cols, config)
    
    # NEW: Simple DoS-focused detector (use UNSCALED data!)
    # Create a copy of training data before scaling
    df_train_for_simple = df_train_unscaled.copy()
    
    # Manually extract DoS features WITHOUT scaling
    dos_feature_names = [
        'na_ratio', 'max_gap', 'mean_gap', 'n_gaps',
        'iat_mean', 'iat_std', 'iat_max',
        'throughput', 'latency_spike_ratio', 'max_consecutive_loss',
        'n_received', 'n_dropped', 'n_delayed',
        'received_ratio', 'dropped_ratio', 'delayed_ratio',
        'max_consecutive_drops', 'consecutive_drop_ratio',
        'packet_loss_rate', 'burst_detected', 
        'drop_clustering_score', 'drop_gap_mean', 'drop_gap_std',
        'max_subwindow_loss_rate'
    ]
    
    # Filter to only existing features
    simple_features = [f for f in dos_feature_names if f in df_train.columns]
    
    print(f"[TRAIN] Simple DoS Detector (Decision Tree - NO SCALING)")
    print(f"  Using {len(simple_features)} raw DoS features")
    
    from sklearn.tree import DecisionTreeClassifier
    model_simple = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=30,
        min_samples_leaf=15,
        class_weight='balanced',
        random_state=config.SEED
    )
    
    X_train_simple = df_train_for_simple[simple_features].values
    y_train = df_train_for_simple["label"].values
    model_simple.fit(X_train_simple, y_train)
    
    print(f"  Fitted on {len(X_train_simple)} samples")
    
    # Multi-class classifier
    model_multiclass = train_multiclass_classifier(df_train, feature_cols, config)
    
    # NEW: Optional LSTM model
    model_lstm = None
    if config.USE_LSTM:
        model_lstm = train_lstm_model(df_train, feature_cols, config)
    
    # 10. Evaluation
    hline("8. Evaluation")
    
    # NEW: Evaluate simple DoS detector FIRST (without scaling!)
    print("\n" + "="*80)
    print("PRIMARY MODEL FOR PRESENTATION:")
    print("="*80)
    results_simple = evaluate_binary_classifier(model_simple, df_test_unscaled, simple_features, name="Simple DoS Detector (Decision Tree)")
    
    print("\n" + "="*80)
    print("BASELINE MODELS (for comparison):")
    print("="*80)
    
    # Binary evaluation
    results = evaluate_binary_classifier(model_binary, df_test, feature_cols, name="Binary Classifier (HGB)")
    
    # Multi-class evaluation
    evaluate_multiclass_classifier(model_multiclass, df_test, feature_cols)
    
    # NEW: Detection latency
    latency_metrics = compute_detection_latency(df_test, results["y_pred"])
    
    # Localization (extract attack targets from data generation)
    attack_targets = df_test[df_test["label"] == 1]["bus"].unique().tolist()
    compute_localization_metrics(df_test, results["y_pred"], attack_targets)
    
    # Per-community metrics
    compute_per_community_metrics(df_test, results["y_pred"], communities)
    
    print("\n" + "="*80)
    print("📊 PRESENTATION SUMMARY - DoS DETECTION RESULTS")
    print("="*80)
    print("\n🎯 PRIMARY MODEL: Simple DoS Detector")
    print(f"   AUROC:          {results_simple['auroc']:.1%}")
    print(f"   F1 Score:       {results_simple['f1']:.1%}")
    print(f"   Precision:      {results_simple['precision']:.1%}")
    print(f"   Recall:         {results_simple['recall']:.1%}")
    
    tn, fp, fn, tp = confusion_matrix(df_test_unscaled["label"], results_simple["y_pred"]).ravel()
    false_alarm = fp / (fp + tn)
    detection = tp / (tp + fn)
    print(f"   False Alarms:   {false_alarm:.1%}")
    print(f"   Detection Rate: {detection:.1%}")
    
    print("\n📈 KEY FINDINGS:")
    if results_simple['auroc'] > 0.75:
        print("   ✅ Strong attack detection capability")
    else:
        print("   ⚠️  Moderate detection - attacks may need more intensity")
    
    if false_alarm < 0.20:
        print("   ✅ Low false alarm rate - operationally viable")
    else:
        print("   ⚠️  High false alarms - needs threshold tuning")
    
    print("\n💡 FOR PRESENTATION:")
    print("   - Focus on Simple DoS Detector results")
    print("   - Emphasize interpretability (Decision Tree)")
    print("   - Show feature importance of availability metrics")
    print("   - Discuss trade-offs: precision vs recall")
    
    # Save presentation summary
    summary_path = config.OUTPUT_DIR / "PRESENTATION_SUMMARY.txt"
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("DoS DETECTION RESULTS - PRESENTATION SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: Simple DoS Detector (Decision Tree)\n")
        f.write(f"Features: {len(simple_features)} availability/timing metrics\n\n")
        f.write(f"Performance:\n")
        f.write(f"  - AUROC:          {results_simple['auroc']:.1%}\n")
        f.write(f"  - F1 Score:       {results_simple['f1']:.1%}\n")
        f.write(f"  - Precision:      {results_simple['precision']:.1%}\n")
        f.write(f"  - Recall:         {results_simple['recall']:.1%}\n")
        f.write(f"  - False Alarms:   {false_alarm:.1%}\n")
        f.write(f"  - Detection Rate: {detection:.1%}\n")
    
    print(f"\n📄 Summary saved to: {summary_path}")
    print("="*80 + "\n")
    
    # 11. Feature importance
    hline("9. Feature Importance (Top 20)")
    
    try:
        # Method 1: Try multiclass (Random Forest always has feature_importances_)
        if hasattr(model_multiclass, 'feature_importances_'):
            importances = model_multiclass.feature_importances_
            model_name = "Random Forest MultiClass"
            print(f"[INFO] Using {model_name} for feature importance")
        # Method 2: Try binary model
        elif hasattr(model_binary, 'feature_importances_'):
            importances = model_binary.feature_importances_
            model_name = "Binary HGB"
        # Method 3: Permutation importance as fallback
        else:
            from sklearn.inspection import permutation_importance
            print("[INFO] Computing permutation importance (this may take a moment)...")
            perm_importance = permutation_importance(
                model_binary, df_test[feature_cols].values, df_test["label"].values,
                n_repeats=10, random_state=config.SEED, n_jobs=-1
            )
            importances = perm_importance.importances_mean
            model_name = "Permutation"
        
        # Sort and display
        indices = np.argsort(importances)[::-1]
        
        print(f"\n[IMPORTANCE] Top 20 Features ({model_name}):")
        print(f"{'Rank':<6}{'Feature':<50}{'Importance':<12}{'Category':<12}")
        print("-" * 80)
        
        for i in range(min(20, len(indices))):
            idx = indices[i]
            feat = feature_cols[idx]
            
            # Categorize feature
            if any(x in feat for x in ['freq', 'rocof', 'interbus']):
                cat = "[FREQ/ROT]"
            elif any(x in feat for x in ['throughput', 'jitter', 'latency']):
                cat = "[NETWORK]"
            elif any(x in feat for x in ['na_ratio', 'gap', 'iat']):
                cat = "[AVAIL]"
            elif any(x in feat for x in ['innov', 'update']):
                cat = "[PHYS]"
            elif any(x in feat for x in ['corr', 'angle']):
                cat = "[CORR]"
            elif any(x in feat for x in ['deriv', 'stale', 'residual']):
                cat = "[SHAPE]"
            else:
                cat = "[OTHER]"
            
            print(f"{i+1:<6}{feat[:48]:<50}{importances[idx]:<12.6f}{cat:<12}")
        
        # Save to CSV
        importance_df = pd.DataFrame({
            "rank": range(1, len(indices) + 1),
            "feature": [feature_cols[idx] for idx in indices],
            "importance": [importances[idx] for idx in indices]
        })
        importance_df.to_csv(config.OUTPUT_DIR / "feature_importance.csv", index=False)
        print(f"\n[SAVE] Full feature importance saved to {config.OUTPUT_DIR / 'feature_importance.csv'}")
        
        # Category-wise summary
        print(f"\n[SUMMARY] Feature Importance by Category:")
        cat_importance = {
            "Frequency/Rotor": 0.0,
            "Network": 0.0,
            "Availability/Timing": 0.0,
            "Physics/Innovation": 0.0,
            "Correlation": 0.0,
            "Shape/Staleness": 0.0,
            "Other": 0.0
        }
        
        for idx in range(len(feature_cols)):
            feat = feature_cols[idx]
            imp = importances[idx]
            if any(x in feat for x in ['freq', 'rocof', 'interbus']):
                cat_importance["Frequency/Rotor"] += imp
            elif any(x in feat for x in ['throughput', 'jitter', 'latency']):
                cat_importance["Network"] += imp
            elif any(x in feat for x in ['na_ratio', 'gap', 'iat']):
                cat_importance["Availability/Timing"] += imp
            elif any(x in feat for x in ['innov', 'update']):
                cat_importance["Physics/Innovation"] += imp
            elif any(x in feat for x in ['corr', 'angle']):
                cat_importance["Correlation"] += imp
            elif any(x in feat for x in ['deriv', 'stale', 'residual']):
                cat_importance["Shape/Staleness"] += imp
            else:
                cat_importance["Other"] += imp
        
        total_imp = sum(cat_importance.values())
        for cat, imp in sorted(cat_importance.items(), key=lambda x: x[1], reverse=True):
            pct = (imp / total_imp * 100) if total_imp > 0 else 0
            print(f"  {cat:<28} {imp:>8.4f} ({pct:>5.1f}%)")
    
    except Exception as e:
        print(f"[ERROR] Could not compute feature importance: {e}")
        import traceback
        traceback.print_exc()

    
    # 12. Save models and results
    hline("10. Saving Models")
    
    import joblib
    joblib.dump(model_binary, config.OUTPUT_DIR / "model_binary.joblib")
    joblib.dump(model_multiclass, config.OUTPUT_DIR / "model_multiclass.joblib")
    joblib.dump(scaler, config.OUTPUT_DIR / "scaler.joblib")
    
    if model_lstm:
        model_lstm.save(config.OUTPUT_DIR / "model_lstm.h5")
    
    # Save predictions
    df_test_save = df_test.copy().reset_index(drop=True)
    df_test_save["pred"] = results["y_pred"]
    df_test_save["pred_proba"] = results["y_pred_proba"]
    df_test_save.to_csv(config.OUTPUT_DIR / "test_predictions.csv", index=False)
    
    # Save latency metrics
    latency_df = pd.DataFrame([latency_metrics])
    latency_df.to_csv(config.OUTPUT_DIR / "detection_latency.csv", index=False)
    
    print(f"\n[SAVE] Models saved to {config.OUTPUT_DIR}")
    
    hline("COMPLETE")
    print(f"Results saved in: {config.OUTPUT_DIR}")
    print(f"\nData files:")
    print(f"  - dos_features_118bus_enhanced.csv  (full dataset)")
    print(f"  - test_predictions.csv              (predictions on test set)")
    print(f"  - detection_latency.csv             (time-to-detect metrics)")
    print(f"\nModels:")
    print(f"  - model_binary.joblib               (binary classifier)")
    print(f"  - model_multiclass.joblib           (multi-class classifier)")
    print(f"  - scaler.joblib                     (feature scaler)")
    if model_lstm:
        print(f"  - model_lstm.h5                     (LSTM sequence model)")
    
    print(f"\n{'='*80}")
    print(f"IMPROVED VISUALIZATIONS ({config.VIZ_DIR}):")
    print(f"{'='*80}")
    print(f"\n✨ Physical Layout Visualizations (WITH BUS LABELS):")
    print(f"  - topology_physical_kamada_kawai_labeled.png  (energy-minimizing layout)")
    print(f"  - topology_physical_spring_labeled.png        (spring force layout)")
    print(f"  - topology_physical_circular_labeled.png      (circular layout - no overlap)")
    print(f"\n📊 Analysis Visualizations:")
    print(f"  - topology_layout_comparison.png              (compare 4 layouts)")
    print(f"  - topology_connectivity_heatmap.png           (node degree heatmap)")
    print(f"  - topology_comprehensive_overview.png         (6-panel dashboard)")
    print(f"\n🔍 Regional Zoom Views:")
    print(f"  - topology_zoom_high_connectivity.png         (network hub region)")
    print(f"  - topology_zoom_pmu_region.png               (PMU-dense area)")
    print(f"  - topology_zoom_critical_region.png          (critical buses)")
    print(f"\n  ➤ Total: 9 high-resolution visualizations")
    print(f"  ➤ All images include bus labels and coordinate grids")
    print(f"  ➤ Multiple layouts show different spatial perspectives")
    print(f"\n{'='*80}")


if __name__ == "__main__":
    main()