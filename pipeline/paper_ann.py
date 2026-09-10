"""
paper_ann.py — Reproducción de la arquitectura ANN del paper original.

Paper ANN: 369 neuronas, 1 hidden layer, ReLU hidden, ReLU output, MSE loss.
Entrenamiento: AdamW, ReduceLROnPlateau, batch=32, epochs=250, early stopping, seed=30.
Post-procesado: clip(pred, 1.0, 100.0).
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
from typing import Tuple, Dict, Any, Optional

from eit_utils import (
    SIGMA_MIN, SIGMA_MAX, UMBRAL_OBJETO,
    split_fijo_paper, make_loader, predecir, calcular_metricas,
    cargar_caso_A, construir_entradas_432, scale_sigma, unscale_sigma,
)

SEED = 30
N_HIDDEN = 369
BATCH_SIZE = 32
EPOCHS = 250
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 20


def set_seed(seed: int = SEED):
    """Fija semillas para reproducibilidad."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PaperANN(nn.Module):
    """
    Arquitectura ANN del paper original:
    - 1 hidden layer con 369 neuronas
    - ReLU en hidden layer
    - ReLU en output layer (TU activación)
    - Input: 432 (voltajes normalizados caso A)
    - Output: 844 (sigmas escaladas)
    """
    
    def __init__(self, input_dim: int = 432, hidden_dim: int = N_HIDDEN, output_dim: int = 844):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_dim, output_dim)
        self.output_relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.hidden(x))
        x = self.output_relu(self.output(x))
        return x


def crear_modelo_paper(input_dim: int = 432) -> PaperANN:
    """Crea instancia de PaperANN con arquitectura fija del paper."""
    set_seed(SEED)
    return PaperANN(input_dim=input_dim)


def entrenar_paper_ann(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    input_dim: int = 432,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    seed: int = SEED,
    device: Optional[str] = None,
) -> Tuple[PaperANN, Dict[str, list], Dict[str, Any]]:
    """
    Entrena el modelo PaperANN con hiperparámetros del paper.
    
    Returns:
        - modelo entrenado
        - historiales: {'train_loss': [...], 'val_loss': [...], 'lr': [...]}
        - info_entrenamiento: {'epochs_trained': int, 'best_val_loss': float, 'best_epoch': int}
    """
    set_seed(seed)
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    modelo = PaperANN(input_dim=input_dim).to(device)
    criterio = nn.MSELoss()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode='min', factor=0.5, patience=10
    )
    
    train_loader = make_loader(X_train, Y_train, shuffle=True, batch_size=batch_size)
    val_loader = make_loader(X_val, Y_val, shuffle=False, batch_size=batch_size)
    
    hist_train, hist_val, hist_lr = [], [], []
    best_val_loss = float('inf')
    best_epoch = 0
    epochs_no_improve = 0
    best_state = None
    
    for epoca in range(1, epochs + 1):
        modelo.train()
        tot_t = 0.0
        for X_b, Y_b in train_loader:
            X_b, Y_b = X_b.to(device), Y_b.to(device)
            optimizador.zero_grad()
            loss = criterio(modelo(X_b), Y_b)
            loss.backward()
            optimizador.step()
            tot_t += loss.item()
        
        modelo.eval()
        tot_v = 0.0
        with torch.no_grad():
            for X_b, Y_b in val_loader:
                X_b, Y_b = X_b.to(device), Y_b.to(device)
                tot_v += criterio(modelo(X_b), Y_b).item()
        
        lt = tot_t / len(train_loader)
        lv = tot_v / len(val_loader)
        current_lr = optimizador.param_groups[0]['lr']
        
        hist_train.append(lt)
        hist_val.append(lv)
        hist_lr.append(current_lr)
        
        scheduler.step(lv)
        
        if lv < best_val_loss:
            best_val_loss = lv
            best_epoch = epoca
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping en época {epoca} (best epoch: {best_epoch})")
                break
    
    if best_state is not None:
        modelo.load_state_dict(best_state)
    
    info = {
        'epochs_trained': len(hist_train),
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
    }
    
    historiales = {'train_loss': hist_train, 'val_loss': hist_val, 'lr': hist_lr}
    
    return modelo, historiales, info


def evaluar_modelo(
    modelo: nn.Module,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evalúa el modelo en test set con post-procesado clip(1.0, 100.0).
    
    Returns:
        Diccionario con métricas: rmse, mae, r2, mape_media, mape_std, accuracy, kappa, n_muestras
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    modelo.eval()
    modelo.to(device)
    
    with torch.no_grad():
        X_tensor = torch.tensor(X_test).float().to(device)
        pred_scaled = modelo(X_tensor).cpu().numpy()
    
    pred = np.clip(unscale_sigma(pred_scaled), SIGMA_MIN, SIGMA_MAX)
    gt = unscale_sigma(Y_test)
    
    metricas = calcular_metricas(gt, pred)
    return metricas


def preparar_datos_caso_A() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Carga Caso A y aplica split fijo del paper.
    
    Returns:
        X_train, Y_train, X_val, Y_val, X_test, Y_test (todos escalados para entrenamiento)
    """
    volt, sig = cargar_caso_A()
    X = construir_entradas_432(volt)
    Y = scale_sigma(sig)
    
    train_idx, val_idx, test_idx = split_fijo_paper()
    
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    X_test, Y_test = X[test_idx], Y[test_idx]
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test


def pipeline_completo_paper_ann(
    input_dim: int = 432,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    seed: int = SEED,
) -> Tuple[PaperANN, Dict[str, list], Dict[str, Any], Dict[str, Any]]:
    """
    Pipeline completo: carga datos, entrena PaperANN, evalúa en test.
    
    Returns:
        - modelo entrenado
        - historiales de entrenamiento
        - info de entrenamiento
        - métricas en test
    """
    print("Cargando y preparando datos Caso A...")
    X_train, Y_train, X_val, Y_val, X_test, Y_test = preparar_datos_caso_A()
    print(f"Shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    print("Entrenando PaperANN...")
    modelo, historiales, info = entrenar_paper_ann(
        X_train, Y_train, X_val, Y_val,
        input_dim=input_dim,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        seed=seed,
    )
    print(f"Entrenamiento completado: {info}")
    
    print("Evaluando en test...")
    metricas_test = evaluar_modelo(modelo, X_test, Y_test)
    print(f"Métricas test: {metricas_test}")
    
    return modelo, historiales, info, metricas_test


if __name__ == "__main__":
    modelo, hist, info, metricas = pipeline_completo_paper_ann()
    print("\n=== RESULTADOS FINALES ===")
    print(f"Epochs entrenadas: {info['epochs_trained']}")
    print(f"Best epoch: {info['best_epoch']}")
    print(f"Best val loss: {info['best_val_loss']:.6f}")
    print(f"Test RMSE: {metricas['rmse']:.4f}")
    print(f"Test MAE: {metricas['mae']:.4f}")
    print(f"Test R2: {metricas['r2']:.4f}")
    print(f"Test MAPE: {metricas['mape_media']:.2f}% ± {metricas['mape_std']:.2f}%")
    print(f"Test Accuracy: {metricas['accuracy']:.2f}%")
    print(f"Test Kappa: {metricas['kappa']:.4f}")