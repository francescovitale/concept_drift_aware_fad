import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
import copy

class GRUForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim=16, num_layers=1):
        super(GRUForecaster, self).__init__()
        
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        
        last_out = out[:, -1, :] 
        
        prediction = self.fc(last_out)
        return prediction

def load_features(filepath):
    df = pd.read_csv(filepath)
    feature_cols = [c for c in df.columns if 'feature_' in c]
    return df[feature_cols].values

def load_labels(filepath):
    df = pd.read_csv(filepath)
    return df['is_anomaly'].values

def create_forecast_sequences(data, seq_length=10):
    padded_data = np.vstack([np.tile(data[0], (seq_length, 1)), data])
    
    X_seq = []
    y_target = []
    
    for i in range(len(data)):
        seq = padded_data[i : i + seq_length]
        X_seq.append(seq)
        
        y_target.append(data[i])
        
    return np.array(X_seq), np.array(y_target)

def train_local_model(model, X_train, seq_length=10, epochs=20, lr=0.005, batch_size=128):
    local_model = copy.deepcopy(model)
    optimizer = optim.Adam(local_model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    local_model.train()
    
    X_seq, y_target = create_forecast_sequences(X_train, seq_length)
    
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(y_target, dtype=torch.float32)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        for inputs, targets in loader:
            optimizer.zero_grad()
            predictions = local_model(inputs)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            
    return local_model.state_dict()

def federated_averaging(global_model, client_weights_list):
    global_dict = global_model.state_dict()
    
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_weights[k] for client_weights in client_weights_list], 0).mean(0)
        
    global_model.load_state_dict(global_dict)
    return global_model

def calculate_prediction_errors(model, X, seq_length=10):
    model.eval()
    X_seq, y_target = create_forecast_sequences(X, seq_length)
    
    X_tensor = torch.tensor(X_seq, dtype=torch.float32)
    y_tensor = torch.tensor(y_target, dtype=torch.float32)
    
    with torch.no_grad():
        predictions = model(X_tensor)
        errors = torch.mean((y_tensor - predictions) ** 2, dim=1).numpy()
        
    return errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Standard GRU Anomaly Detection")
    parser.add_argument("--scenario", type=str, required=True, choices=["no_dd", "dd", "dd_fl"], help="Scenario to run.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the temporary Input folder.")
    parser.add_argument("--out_dir", type=str, required=True, help="Path to the temporary Output folder.")
    parser.add_argument("--window", type=int, default=1000, help="Window size (for logging).")
    parser.add_argument("--concepts", type=int, default=5, help="Number of concepts.")
    parser.add_argument("--nodes", type=int, default=3, help="Number of distributed nodes.")
    parser.add_argument("--seq_len", type=int, default=10, help="Look-back sequence length for the GRU.")
    
    args = parser.parse_args()
    
    print(f"\n{'='*50}")
    print(f" EXPERIMENT: Predictive GRU | SCENARIO: {args.scenario.upper()}")
    print(f"{'='*50}")

    scenario_path = os.path.join(args.data_dir, args.scenario)
    os.makedirs(args.out_dir, exist_ok=True)
    
    results_log = []
    global_model = None
    global_threshold = None

    for concept_id in range(args.concepts):
        print(f"\n--- CONCEPT {concept_id} ---")
        
        if args.scenario == "no_dd":
            if concept_id == 0:
                train_file = os.path.join(scenario_path, f"concept_0_train_D1.csv")
                X_train = load_features(train_file)
                
                if global_model is None:
                    global_model = GRUForecaster(input_dim=X_train.shape[1])
                
                weights = train_local_model(global_model, X_train, seq_length=args.seq_len)
                global_model.load_state_dict(weights)
                
                train_errors = calculate_prediction_errors(global_model, X_train, seq_length=args.seq_len)
                global_threshold = np.percentile(train_errors, 99.9)
                
                print(f"  [Train] Trained on Concept 0 (D1). Model frozen. Threshold: {global_threshold:.4f}")
            else:
                print(f"  [Train] Skipping training. Using frozen Concept 0 model.")

        elif args.scenario == "dd":
            train_file = os.path.join(scenario_path, f"concept_{concept_id}_train_D1.csv")
            X_train = load_features(train_file)
            
            if global_model is None:
                global_model = GRUForecaster(input_dim=X_train.shape[1])
                
            weights = train_local_model(global_model, X_train, seq_length=args.seq_len)
            global_model.load_state_dict(weights)
            
            train_errors = calculate_prediction_errors(global_model, X_train, seq_length=args.seq_len)
            global_threshold = np.percentile(train_errors, 99.9)
            
            print(f"  [Train] Retrained locally on Node D1. Threshold: {global_threshold:.4f}")

        elif args.scenario == "dd_fl":
            if global_model is None:
                sample_file = os.path.join(scenario_path, f"concept_{concept_id}_train_D1.csv")
                sample_X = load_features(sample_file)
                global_model = GRUForecaster(input_dim=sample_X.shape[1])

            client_weights_list = []
            
            for n in range(args.nodes):
                train_file = os.path.join(scenario_path, f"concept_{concept_id}_train_D{n+1}.csv")
                X_train = load_features(train_file)
                
                local_weights = train_local_model(global_model, X_train, seq_length=args.seq_len)
                client_weights_list.append(local_weights)
                
            global_model = federated_averaging(global_model, client_weights_list)
            
            ref_X_train = load_features(os.path.join(scenario_path, f"concept_{concept_id}_train_D1.csv"))
            train_errors = calculate_prediction_errors(global_model, ref_X_train, seq_length=args.seq_len)
            global_threshold = np.percentile(train_errors, 99.9)
            
            print(f"  [Train] FedAvg completed across {args.nodes} nodes. Threshold: {global_threshold:.4f}")

        test_files = [f"concept_{concept_id}_test_D{n+1}.csv" for n in range(args.nodes)] + [f"concept_{concept_id}_test_Anomaly.csv"]
        
        all_y_true = []
        all_y_pred = []
        all_scores = []
        
        for t_file in test_files:
            file_path = os.path.join(scenario_path, t_file)
            X_test = load_features(file_path)
            y_test = load_labels(file_path) 
            
            scores = calculate_prediction_errors(global_model, X_test, seq_length=args.seq_len)
            predictions = (scores > global_threshold).astype(int)
            
            all_y_true.extend(y_test)
            all_y_pred.extend(predictions)
            all_scores.extend(scores)
            
        tn, fp, fn, tp = confusion_matrix(all_y_true, all_y_pred).ravel()
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0 
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0 
        f1 = f1_score(all_y_true, all_y_pred)
        
        try:
            auroc = roc_auc_score(all_y_true, all_scores)
        except ValueError:
            auroc = 0.5 
            
        print(f"  [Eval] F1: {f1:.4f} | AUROC: {auroc:.4f} | TPR: {tpr:.4f} | FPR: {fpr:.4f}")
        
        results_log.append({
            "window_size": args.window,
            "scenario": args.scenario,
            "concept_id": concept_id,
            "f1_score": f1,
            "auroc": auroc,
            "tpr": tpr,
            "fpr": fpr
        })

    results_df = pd.DataFrame(results_log)
    
    csv_out_file = os.path.join(args.out_dir, "metrics.csv")
    results_df.to_csv(csv_out_file, index=False)
    
    avg_f1 = results_df['f1_score'].mean()
    avg_auroc = results_df['auroc'].mean()
    avg_tpr = results_df['tpr'].mean()
    avg_fpr = results_df['fpr'].mean()
    
    txt_out_file = os.path.join(args.out_dir, "averaged_metrics.txt")
    with open(txt_out_file, "w") as f:
        f.write(f"=== Predictive GRU Aggregated Results ===\n")
        f.write(f"Scenario:    {args.scenario.upper()}\n")
        f.write(f"Window Size: {args.window}\n")
        f.write(f"Concepts:    {args.concepts}\n")
        f.write(f"--------------------------------------\n")
        f.write(f"Average F1:    {avg_f1:.4f}\n")
        f.write(f"Average AUROC: {avg_auroc:.4f}\n")
        f.write(f"Average TPR:   {avg_tpr:.4f}\n")
        f.write(f"Average FPR:   {avg_fpr:.4f}\n")

    print(f"\n[Success] Detailed metrics saved to {csv_out_file}")
    print(f"[Success] Averaged metrics saved to {txt_out_file}")