import numpy as np
import pandas as pd
import argparse
import os

def generate_base_concept_parameters(num_concepts: int, num_features: int, random_state: int = 42) -> list:
    np.random.seed(random_state)
    base_params = []
    
    for _ in range(num_concepts):
        concept_params = []
        for _ in range(num_features):
            concept_params.append({
                'amplitude': np.random.uniform(1.0, 5.0),
                'frequency': np.random.uniform(0.01, 0.1),
                'phase': np.random.uniform(0, 2 * np.pi),
                'mean_offset': np.random.uniform(-10, 10),
                'noise_level': np.random.uniform(0.2, 1.5),
                'drift_freq': np.random.uniform(0.0001, 0.0005) # Shared drift so anomalies can clone it perfectly
            })
        base_params.append(concept_params)
        
    return base_params

def generate_node_time_series(base_params: list, context_window: int, node_id: str, random_state: int, variance_factor: float = 0.05) -> pd.DataFrame:
    np.random.seed(random_state)
    num_concepts = len(base_params)
    num_features = len(base_params[0])
    time_steps = np.arange(context_window)
    
    all_data = []
    concept_labels = []
    
    for concept_id in range(num_concepts):
        concept_window_data = np.zeros((context_window, num_features))
        
        for feature_idx in range(num_features):
            bp = base_params[concept_id][feature_idx]
            
            amp = bp['amplitude'] * np.random.uniform(1 - variance_factor, 1 + variance_factor)
            freq = bp['frequency'] * np.random.uniform(1 - (variance_factor/2), 1 + (variance_factor/2))
            mean_off = bp['mean_offset'] + np.random.uniform(-variance_factor * 5, variance_factor * 5)
            phase = bp['phase'] + np.random.uniform(-variance_factor * np.pi, variance_factor * np.pi)
            noise = max(0.01, bp['noise_level'] * np.random.uniform(1 - variance_factor, 1 + variance_factor))
            
            drift_freq = bp['drift_freq']
            sensor_drift = np.sin(2 * np.pi * drift_freq * time_steps + phase) * (amp * 0.25)
            
            signal = (
                amp * np.sin(2 * np.pi * freq * time_steps + phase) 
                + mean_off 
                + np.random.normal(0, noise * 0.3, context_window) 
                + sensor_drift
            )
            concept_window_data[:, feature_idx] = signal
            
        all_data.append(concept_window_data)
        concept_labels.extend([concept_id] * context_window)
        
    full_data = np.vstack(all_data)
    columns = [f"feature_{i}" for i in range(num_features)]
    df = pd.DataFrame(full_data, columns=columns)
    df['concept_id'] = concept_labels
    df['is_anomaly'] = 0  
    df['node_id'] = node_id
    
    return df

def generate_anomalous_concept(concept_params: list, length: int, random_state: int) -> pd.DataFrame:
    np.random.seed(random_state)
    num_features = len(concept_params)
    data = np.zeros((length, num_features))
    time_steps = np.arange(length)
    
    for feature_idx in range(num_features):
        bp = concept_params[feature_idx]
        
        amp = bp['amplitude']
        freq = bp['frequency']
        mean_off = bp['mean_offset']
        phase = bp['phase']
        noise = max(0.01, bp['noise_level'])
        drift_freq = bp['drift_freq']
        
        sensor_drift = np.sin(2 * np.pi * drift_freq * time_steps + phase) * (amp * 0.25)
        
        signal = (
            amp * np.sin(2 * np.pi * freq * time_steps + phase) 
            + mean_off
            + np.random.normal(0, noise * 0.3, length)
            + sensor_drift
        )
        
        mask_2 = (time_steps % 2 != 0)
        mask_4 = (time_steps % 4 == 2)
        mask_8 = (time_steps % 8 == 4)
        mask_16 = (time_steps % 16 == 8)
        
        anomaly_mask = mask_2 | mask_4 | mask_8 | mask_16
        
        spike_magnitudes = np.where(time_steps % 2 == 0, amp * 5.0, -amp * 5.0)
        
        signal[anomaly_mask] += spike_magnitudes[anomaly_mask]
        
        data[:, feature_idx] = signal

    columns = [f"feature_{i}" for i in range(num_features)]
    df = pd.DataFrame(data, columns=columns)
    df['concept_id'] = -1 
    df['is_anomaly'] = 1  
    df['node_id'] = "Anomaly"
    
    return df

def save_datasets_to_disk(no_dd: dict, dd: dict, dd_fl: dict, base_dir: str):
    scenarios = {"no_dd": no_dd, "dd": dd, "dd_fl": dd_fl}
    
    for scenario_name, dataset_dict in scenarios.items():
        scenario_dir = os.path.join(base_dir, scenario_name)
        os.makedirs(scenario_dir, exist_ok=True)
        
        for concept_name, splits in dataset_dict.items():
            for node_id, df in splits['train'].items():
                df.to_csv(os.path.join(scenario_dir, f"{concept_name}_train_{node_id}.csv"), index=False)
            for node_id, df in splits['test'].items():
                df.to_csv(os.path.join(scenario_dir, f"{concept_name}_test_{node_id}.csv"), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate decimated dataset runs.")
    
    parser.add_argument("-k", "--nodes", type=int, default=3, help="Number of distributed nodes.")
    parser.add_argument("-c", "--concepts", type=int, default=4, help="Number of concepts.")
    parser.add_argument("-f", "--features", type=int, default=3, help="Number of features.")
    parser.add_argument("-b", "--base_window", type=int, default=10000, help="Starting high-res window size.")
    parser.add_argument("-d", "--num_decimations", type=int, default=5, help="Number of downsampled variations.")
    parser.add_argument("-r", "--train_ratio", type=float, default=0.7, help="Ratio used for training.")
    parser.add_argument("-v", "--variance", type=float, default=0.05, help="Variance factor between nodes.")
    parser.add_argument("-n", "--num_datasets", type=int, default=5, help="Number of independent generation runs.")
    parser.add_argument("-o", "--out_dir", type=str, default="Output", help="Base directory name.")
    
    args = parser.parse_args()

    print(f"Generating {args.num_datasets} runs with {args.num_decimations} decimation steps each...")

    for i in range(args.num_datasets):
        seed_offset = i * 1000
        print(f"\n---> Building Dataset Run {i+1} (Seed Offset: {seed_offset})")
        
        base_params = generate_base_concept_parameters(args.concepts, args.features, random_state=42)
        
        nodes_data_base = {}
        for n in range(args.nodes):
            node_name = f'D{n+1}'
            nodes_data_base[node_name] = generate_node_time_series(
                base_params, args.base_window, node_name, 
                random_state=42 + n + seed_offset, 
                variance_factor=args.variance
            )
            
        base_train_size = int(args.base_window * args.train_ratio)
        base_test_size = args.base_window - base_train_size
        
        anomalies_base = {}
        for c in range(args.concepts):
            anomalies_base[c] = generate_anomalous_concept(
                base_params[c], base_test_size, random_state=999 + seed_offset + c
            )

        for dec_idx in range(args.num_decimations):
            factor = 2 ** dec_idx 
            current_window = args.base_window // factor
            current_train_size = int(current_window * args.train_ratio)
            
            print(f"     -> Decimating: Factor 1/{factor} (New Window Size: {current_window})")
            
            nodes_data = {k: v.iloc[::factor].reset_index(drop=True) for k, v in nodes_data_base.items()}
            dataset_no_dd, dataset_dd, dataset_dd_fl = {}, {}, {}
            
            for c in range(args.concepts):
                start_idx = c * current_window
                mid_idx = start_idx + current_train_size
                end_idx = start_idx + current_window

                anomaly_df = anomalies_base[c].iloc[::factor].reset_index(drop=True)

                test_sets = {}
                for n in range(args.nodes):
                    test_sets[f'D{n+1}'] = nodes_data[f'D{n+1}'].iloc[mid_idx:end_idx].copy()
                test_sets['Anomaly'] = anomaly_df.copy()

                dataset_no_dd[f'concept_{c}'] = {'train': {'D1': nodes_data['D1'].iloc[0:current_train_size].copy()}, 'test': test_sets}
                dataset_dd[f'concept_{c}'] = {'train': {'D1': nodes_data['D1'].iloc[start_idx:mid_idx].copy()}, 'test': test_sets}

                dd_fl_train = {}
                for n in range(args.nodes):
                    dd_fl_train[f'D{n+1}'] = nodes_data[f'D{n+1}'].iloc[start_idx:mid_idx].copy()
                dataset_dd_fl[f'concept_{c}'] = {'train': dd_fl_train, 'test': test_sets}
                
            run_dir = os.path.join(args.out_dir, f"window_{current_window}", f"run_{i+1}")
            save_datasets_to_disk(dataset_no_dd, dataset_dd, dataset_dd_fl, base_dir=run_dir)
            
    print("\n[Success] All decimated dataset runs generated.")