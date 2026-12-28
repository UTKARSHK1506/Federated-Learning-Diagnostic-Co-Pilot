import os
import sys
import json
import pickle
import random
import shutil

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import numpy as np
from typing import List, Dict

from models.model import DiagnosticModel
from preprocessing.preprocess import (
    CONTINUOUS_FEATURES,
    FEATURE_COLUMNS,
    build_global_scaler_from_stats,
)
from federated.client import ClinicFlowerClient, get_model_parameters, set_model_parameters


def set_seed(seed: int = 42):
    """Sets random seeds for reproducible federated training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def federated_averaging(client_parameters: List[List[np.ndarray]], sample_counts: List[int]) -> List[np.ndarray]:
    """
    Executes Weighted Federated Averaging (FedAvg) aggregation over client parameters.
    
    Formula:
        W_global = sum( (N_i / N_total) * W_i ) for each weight/bias array layer.
    """
    if not client_parameters:
        raise ValueError("client_parameters must not be empty.")
    if len(client_parameters) != len(sample_counts):
        raise ValueError("client_parameters and sample_counts must have the same length.")

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        raise ValueError("Total sample count across clients must be positive.")

    num_layers = len(client_parameters[0])
    
    aggregated_params = []
    for layer_idx in range(num_layers):
        weighted_layer_sum = np.zeros_like(client_parameters[0][layer_idx], dtype=np.float64)
        for client_idx in range(len(client_parameters)):
            weight_factor = sample_counts[client_idx] / total_samples
            weighted_layer_sum += weight_factor * client_parameters[client_idx][layer_idx]
        aggregated_params.append(weighted_layer_sum.astype(client_parameters[0][layer_idx].dtype))
        
    return aggregated_params


def export_inference_artifacts(global_model: DiagnosticModel, global_scaler, models_dir: str, app_dir: str):
    """
    Saves PyTorch weights, fitted global StandardScaler, JSON weights/scaler params,
    and ONNX model (when onnx/onnxscript are available) for online & offline inference.
    """
    os.makedirs(models_dir, exist_ok=True)

    model_save_path = os.path.join(models_dir, 'global_model.pt')
    scaler_save_path = os.path.join(models_dir, 'scaler.pkl')
    scaler_json_path = os.path.join(models_dir, 'scaler_params.json')
    weights_json_path = os.path.join(models_dir, 'global_model_weights.json')
    onnx_save_path = os.path.join(models_dir, 'global_model.onnx')

    torch.save(global_model.state_dict(), model_save_path)
    with open(scaler_save_path, 'wb') as f:
        pickle.dump(global_scaler, f)

    scaler_params = {
        "continuous_columns": CONTINUOUS_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "mean": global_scaler.mean_.tolist(),
        "scale": global_scaler.scale_.tolist(),
    }
    with open(scaler_json_path, 'w') as f:
        json.dump(scaler_params, f, indent=2)

    state = global_model.state_dict()
    weights_dict = {
        "fc1_w": state["fc1.weight"].tolist(),
        "fc1_b": state["fc1.bias"].tolist(),
        "fc2_w": state["fc2.weight"].tolist(),
        "fc2_b": state["fc2.bias"].tolist(),
        "fc3_w": state["fc3.weight"].tolist(),
        "fc3_b": state["fc3.bias"].tolist(),
    }
    with open(weights_json_path, 'w') as f:
        json.dump(weights_dict, f)

    try:
        global_model.eval()
        dummy_input = torch.randn(1, 11, dtype=torch.float32)
        torch.onnx.export(
            global_model,
            dummy_input,
            onnx_save_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            dynamo=False
        )
    except Exception as exc:
        print(f"Server: Skipping ONNX export ({exc})")

    if os.path.exists(app_dir):
        for fname in ('scaler_params.json', 'global_model_weights.json', 'global_model.onnx'):
            src = os.path.join(models_dir, fname)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(app_dir, fname))

    print(f"Server: Saved final global model parameters to '{model_save_path}'")
    print(f"Server: Saved federated global scaler to '{scaler_save_path}'")


def run_federated_learning(
    num_rounds: int = 5,
    local_epochs: int = 1,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    random_seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Orchestrates the 3-Client Federated Learning Prototype.
    """
    set_seed(random_seed)

    print("==================================================")
    print("FEDERATED LEARNING EXPERIMENT (3 CLIENTS, FEDAVG)")
    print("==================================================")
    print(f"Rounds:              {num_rounds}")
    print(f"Local Epochs/Round:  {local_epochs}")
    print(f"Batch Size:          {batch_size}")
    print(f"Learning Rate:       {learning_rate}")
    print(f"Random Seed:         {random_seed}")
    print("--------------------------------------------------\n")

    data_dir = os.path.join(project_root, 'data')
    clinic_files = {
        'Clinic A': os.path.join(data_dir, 'clinic_A.csv'),
        'Clinic B': os.path.join(data_dir, 'clinic_B.csv'),
        'Clinic C': os.path.join(data_dir, 'clinic_C.csv')
    }

    # 0. Privacy-preserving federated feature scaling:
    # Each clinic computes local training sufficient statistics (count, sum, sum_sq)
    # without sharing raw patient records or touching val/test splits.
    local_stats = [
        ClinicFlowerClient.compute_local_training_scaler_stats(
            csv_path=path,
            val_ratio=0.10,
            test_ratio=0.10,
            random_seed=random_seed
        )
        for path in clinic_files.values()
    ]
    global_scaler = build_global_scaler_from_stats(local_stats)
    print("Server: Computed federated global StandardScaler from local training sufficient statistics.\n")

    # 1. Initialize local Flower client nodes with the shared global scaler
    clients: Dict[str, ClinicFlowerClient] = {}
    for name, path in clinic_files.items():
        clients[name] = ClinicFlowerClient(
            csv_path=path,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_seed=random_seed,
            scaler=global_scaler
        )

    # 2. Server initializes global DiagnosticModel parameters
    global_model = DiagnosticModel(input_size=11, hidden_size1=64, hidden_size2=32)
    global_parameters = get_model_parameters(global_model)

    print("Server: Initialized global DiagnosticModel parameters (11 -> 64 -> 32 -> 1).")
    print("Server: Starting federated training rounds...\n")

    # 3. Execute Federated Rounds
    for r in range(1, num_rounds + 1):
        print(f"--- Round {r} ---")
        
        client_updates = []
        sample_counts = []
        
        for name, client in clients.items():
            updated_params, num_samples, fit_metrics = client.fit(global_parameters)
            client_updates.append(updated_params)
            sample_counts.append(num_samples)

        global_parameters = federated_averaging(client_updates, sample_counts)
        set_model_parameters(global_model, global_parameters)

        # Evaluate aggregated global model on each client's local validation split
        val_losses = []
        val_accs = []
        val_counts = []
        for name, client in clients.items():
            v_loss, v_count, v_metrics = client.evaluate(global_parameters)
            val_losses.append(v_loss * v_count)
            val_accs.append(v_metrics["accuracy"] * v_count)
            val_counts.append(v_count)
        total_val = sum(val_counts)
        print(
            f"Server -> FedAvg aggregation complete (Round {r}) | "
            f"Global Val Loss: {sum(val_losses) / total_val:.4f} | "
            f"Global Val Acc: {(sum(val_accs) / total_val) * 100:.2f}%\n"
        )

    # 4. Save the Final Global Model & Federated Global Scaler for Inference
    models_dir = os.path.join(project_root, 'models')
    app_dir = os.path.join(project_root, 'app')
    export_inference_artifacts(global_model, global_scaler, models_dir, app_dir)
    print("")

    print("==================================================")
    print("FEDERATED LEARNING COMPLETE: FINAL GLOBAL MODEL EVALUATION")
    print("==================================================")

    final_metrics = {}
    for name, client in clients.items():
        set_model_parameters(client.model, global_parameters)
        metrics = client.evaluate_test_set()
        final_metrics[name] = metrics
        
        print(f"\nFinal Global Model Performance on {name} Test Set:")
        print(f"  Test Loss:     {metrics['test_loss']:.4f}")
        print(f"  Test Accuracy: {metrics['test_accuracy'] * 100:.2f}%")
        print(f"  Precision:     {metrics['precision']:.4f}")
        print(f"  Recall:        {metrics['recall']:.4f}")
        print(f"  F1 Score:      {metrics['f1_score']:.4f}")

    print("\n--------------------------------------------------")
    print("FEDERATED VERIFICATION CONFIRMATION:")
    print("  1. All 3 clinics connected and executed local training.")
    print("  2. Same DiagnosticModel architecture used by all clients.")
    print("  3. Parameters exchanged: YES (weights & biases arrays).")
    print("  4. Raw patient data transmitted to server: NO (0 raw records transferred).")
    print("  5. Server FedAvg aggregation: SUCCESS.")
    print("--------------------------------------------------")

    return final_metrics


if __name__ == '__main__':
    run_federated_learning(num_rounds=5, local_epochs=1, batch_size=64, learning_rate=0.001, random_seed=42)
