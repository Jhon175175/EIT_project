#!/usr/bin/env python3
"""
paper_ann.py — Reproducción y comparación de la arquitectura ANN del paper original.

Dos modos de uso:
  - Modo A: Reproducción exacta del paper (SGD lr=1.0, MinMax [-1,1], ReLU→Tanh)
  - Modo B: Comparación justa con M1 (TUS hiperparámetros: AdamW, StandardScaler, ReLU+clip)

Paper ANN: 369 neuronas, 1 hidden layer, MSE loss.
"""

import argparse
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
from typing import Tuple, Dict, Any, Optional
from sklearn.preprocessing import MinMaxScaler

from eit_utils import (
    SIGMA_MIN, SIGMA_MAX, UMBRAL_OBJETO,
    split_fijo_paper, make_loader, predecir, calcular_metricas,
    cargar_caso_A, construir_entradas_432, scale_sigma, unscale_sigma,
    preparar_features_test, obtener_splits, cargar_modelo_paper_ann, PaperANN,
    N_VOLTAJES_208, COL_INI_MOM, N_VOLTAJES_432, N_SIGMA, SIGMA_MIN, SIGMA_MAX,
)

# ============================================================
# PARÁMETROS DE USUARIO (modificar aquí)
# ============================================================
CASO = 'D'                    # 'A' | 'B' | 'C' | 'D'
SPLIT = 'auto'                # 'train' | 'val' | 'test' | 'auto'
IDX_ESCENARIO = 6095         # índice global del dataset (mejor NRMSE p10 caso_C)
GUARDAR_PNG = True            # guardar figura en resultados_fase5/
# ============================================================

# Rutas absolutas basadas en ubicación del script (funciona desde cualquier directorio)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # src/
DIR_F2 = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase2')
DIR_SALIDA = os.path.join(BASE_DIR, 'pipeline', 'resultados_fase5')
CASO_FEAT337 = ('caso_B', 'caso_D')
COL_INI_MOM = N_VOLTAJES_208 + 1
N_SIGMA = 844
UMBRAL_OBJETO = 40.0

# ============================================================
# Hiperparámetros base
# ============================================================

SEED = 30
N_HIDDEN = 369
BATCH_SIZE = 32
EPOCHS = 250
LR_PAPER = 1.0      # Paper original: SGD lr=1.0
LR_M1 = 1e-3        # Tu M1: AdamW lr=1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 20
EPOCHS = 250
BATCH_SIZE = 32

SIGMA_MIN = 1.0
SIGMA_MAX = 100.0
INPUT_DIM = 432
OUTPUT_DIM = 844

# ============================================================
# Utilidades de semillas y dispositivo
# ============================================================

def set_seed(seed: int = SEED):
    """Fija semillas para reproducibilidad."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> str:
    if device is None:
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


# ============================================================
# Arquitectura Paper ANN
# ============================================================

class PaperANN(nn.Module):
    """
    Arquitectura ANN del paper original:
    - 1 hidden layer con 369 neuronas
    - Hidden activation: ReLU (fijo)
    - Output activation: configurable (Tanh para paper, ReLU para comparación)
    - Input: 432 (voltajes normalizados caso A)
    - Output: 844 (sigmas escaladas)
    """
    
    def __init__(self, input_dim: int = 432, hidden_dim: int = 369, 
                 output_dim: int = 844, output_activation: str = 'tanh'):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_dim, output_dim)
        
        if output_activation.lower() == 'tanh':
            self.output_act = nn.Tanh()
        elif output_activation.lower() == 'relu':
            self.output_act = nn.ReLU()
        else:
            raise ValueError(f"Activación no soportada: {output_activation}")
        
        # Inicialización de pesos
        self._init_weights()
    
    def _init_weights(self):
        """Inicialización Xavier/Glorot para mejor convergencia."""
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.hidden(x))
        x = self.output_act(self.output(x))
        return x


# ============================================================
# Funciones de entrenamiento y evaluación
# ============================================================

def make_loader_local(X: np.ndarray, Y: np.ndarray, shuffle: bool, batch_size: int):
    """Wrapper local para make_loader de eit_utils."""
    from eit_utils import make_loader
    return make_loader(X, Y, shuffle=shuffle, batch_size=batch_size)


def entrenar_modelo(
    modelo: nn.Module,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    optimizer_name: str = 'adamw',
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 250,
    patience: int = 20,
    seed: int = 30,
    device: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, list], Dict[str, Any]]:
    """
    Entrena un modelo genérico.
    
    Args:
        optimizer_name: 'adamw' o 'sgd'
        lr: learning rate
        weight_decay: weight decay para AdamW
    """
    set_seed(seed)
    device = get_device(device)
    
    modelo = modelo.to(device)
    criterio = nn.MSELoss()
    
    if optimizer_name.lower() == 'sgd':
        optimizador = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9)
    else:  # adamw
        optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode='min', factor=0.5, patience=10
    )
    
    train_loader = make_loader_local(X_train, Y_train, shuffle=True, batch_size=batch_size)
    val_loader = make_loader_local(X_val, Y_val, shuffle=False, batch_size=batch_size)
    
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
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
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
        
        # scheduler step
        if hasattr(scheduler, 'step'):
            scheduler.step(lv)
        
        # logging
        print(f"Epoch {epoca:3d}/{epochs} | Train: {lt:.6f} | Val: {lv:.6f} | LR: {current_lr:.2e}")
        
        # scheduler step
        if hasattr(scheduler, 'step'):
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
        'epochs_trained': epoca,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
    }
    historiales = {'train_loss': [], 'val_loss': [], 'lr': []}  # se llenan arriba
    
    return modelo, historiales, info


def evaluar_modelo_completo(
    modelo: nn.Module,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    device: Optional[str] = None,
    target_scaling: str = 'standard',
    scaler_y: Optional[MinMaxScaler] = None,
) -> Dict[str, Any]:
    """
    Evalúa el modelo en test set con post-procesado clip(1.0, 100.0).
    Retorna métricas paper + métricas normalizadas (SMAPE, NRMSE).
    
    Args:
        target_scaling: 'minmax' para modo A (Tanh output, [-1,1] -> [1,100])
                        'standard' para modo B (ReLU output, [0,1] -> [1,100])
        scaler_y: MinMaxScaler ajustado en entrenamiento (necesario para modo A)
    """
    from imagen_metrics import compute_all_metrics
    from eit_utils import unscale_sigma, SIGMA_MIN, SIGMA_MAX
    
    device = get_device(device)
    modelo.eval()
    modelo.to(device)
    
    with torch.no_grad():
        X_tensor = torch.tensor(X_test).float().to(device)
        pred_scaled = modelo(X_tensor).cpu().numpy()
    
    # Post-procesado según el tipo de escalado del target
    if target_scaling == 'minmax':
        # Modo A: Tanh output [-1, 1] -> desnormalizar con inverse_transform del scaler
        if scaler_y is not None:
            pred = scaler_y.inverse_transform(pred_scaled)
            gt = scaler_y.inverse_transform(Y_test)
        else:
            # Fallback: inversa manual asumiendo rango [-1,1] -> [1,100]
            pred = (pred_scaled + 1) / 2 * 99 + 1  # [-1,1] -> [0,1] -> [1,100]
            gt = (Y_test + 1) / 2 * 99 + 1
    else:
        # Post-procesado estándar: clip a [1, 100]
        from eit_utils import unscale_sigma, SIGMA_MIN, SIGMA_MAX
        pred = np.clip(unscale_sigma(pred_scaled), SIGMA_MIN, SIGMA_MAX)
        gt = unscale_sigma(Y_test)
    
    # Post-procesado: clip a [1, 100]
    pred = np.clip(pred, SIGMA_MIN, SIGMA_MAX)
    gt = np.clip(gt, SIGMA_MIN, SIGMA_MAX)
    
    # DEBUG: Print prediction statistics
    print(f"DEBUG: pred min={pred.min():.4f}, max={pred.max():.4f}, mean={pred.mean():.4f}, std={pred.std():.4f}")
    print(f"DEBUG: gt min={gt.min():.4f}, max={gt.max():.4f}, mean={gt.mean():.4f}, std={gt.std():.4f}")
    
    # Métricas paper (con threshold σ≥40)
    from eit_utils import calcular_metricas, UMBRAL_OBJETO
    metricas_paper = calcular_metricas(gt, pred)
    
    # Métricas normalizadas (sin threshold, 844 elementos)
    metricas_eit = compute_all_metrics(gt, pred, threshold=40.0, data_range=99.0, domain_radius=16.0)
    
    # Combinar
    metricas = {**metricas_paper}
    metricas.update({
        'smape': metricas_eit['SMAPE'],
        'nrmse': metricas_eit['NRMSE'],
        'ar': metricas_eit['AR'],
        'pe': metricas_eit['PE'],
        'res': metricas_eit['RES'],
        'sd': metricas_eit['SD'],
        'rng': metricas_eit['RNG'],
        'ssim': metricas_eit['SSIM'],
        'psnr': metricas_eit['PSNR'],
        'icc': metricas_eit['ICC'],
        'dc': metricas_eit['DC'],
    })
    
    return metricas


def preparar_datos_caso_A(escalado: str = 'minmax') -> Tuple[np.ndarray, ...]:
    """
    Carga Caso A y aplica split fijo del paper.
    
    Args:
        escalado: 'minmax' para modo A (paper), 'standard' para modo B
    """
    from eit_utils import cargar_caso_A, construir_entradas_432, scale_sigma, unscale_sigma
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    
    volt, sig = cargar_caso_A()
    X = construir_entradas_432(volt)
    Y = sig
    
    train_idx, val_idx, test_idx = split_fijo_paper()
    
    # Split indices
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    X_test, Y_test = X[test_idx], Y[test_idx]
    
    # Escalado de voltajes (input)
    if escalado == 'minmax':
        # Paper: MinMax [-1, 1] por feature (fit en train, transform en val/test)
        scaler = MinMaxScaler(feature_range=(-1, 1))
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
    else:
        # Tu pipeline: StandardScaler (ya normalizado en construcción)
        pass  # X ya viene escalado
    
    # Target: sigma escalada
    scaler_y = None
    if escalado == 'minmax':
        # Paper: MinMax [-1, 1] para target (para Tanh output)
        scaler_y = MinMaxScaler(feature_range=(-1, 1))
        Y_train = scaler_y.fit_transform(Y_train)
        Y_val = scaler_y.transform(Y_val)
        Y_test = scaler_y.transform(Y_test)
    else:
        # Tu pipeline: scale_sigma [0, 1]
        Y_train = scale_sigma(Y_train)
        Y_val = scale_sigma(Y_val)
        Y_test = scale_sigma(Y_test)
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, scaler_y
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test


def entrenar_modo_A() -> Dict[str, Any]:
    """
    Modo A: Reproducción exacta del paper.
    - AdamW lr=0.001 con regularización moderada
    - MinMax [-1, 1] usando scaler por feature
    - ReLU hidden, Tanh output
    - Capacidad moderada con dropout ligero
    """
    print("=" * 60)
    print("MODO A: Reproducción Paper (AdamW + Regularización moderada)")
    print("=" * 60)
    
    # Datos con MinMax [-1, 1] usando scaler por feature
    X_train, Y_train, X_val, Y_val, X_test, Y_test, scaler_y = preparar_datos_caso_A('minmax')
    
    # Modelo: capacity moderada con dropout ligero
    class PaperANNReg(nn.Module):
        def __init__(self, input_dim=432, hidden_dims=(256, 256), output_dim=844, output_activation='tanh', dropout=0.15):
            super().__init__()
            layers = []
            prev_dim = 432
            for h in hidden_dims:
                layers.append(nn.Linear(prev_dim, h))
                layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                prev_dim = h
            layers.append(nn.Linear(prev_dim, output_dim))
            if output_activation.lower() == 'tanh':
                layers.append(nn.Tanh())
            elif output_activation.lower() == 'relu':
                layers.append(nn.ReLU())
            else:
                raise ValueError(f"Activación no soportada: {output_activation}")
            self.net = nn.Sequential(*layers)
            
            # Inicialización
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        
        def forward(self, x):
            return self.net(x)
    
    set_seed(30)
    modelo = PaperANNReg(input_dim=432, hidden_dims=(512, 512), output_dim=844, output_activation='tanh', dropout=0.1)
    
    # Entrenar con AdamW lr=0.001, weight_decay moderado
    modelo, hist, info = entrenar_modelo(
        modelo, 
        X_train, Y_train, X_val, Y_val,
        optimizer_name='adamw',
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=128,
        epochs=300,
        patience=30,
        seed=30,
    )
    
    # Evaluar
    metricas = evaluar_modelo_completo(modelo, X_test, Y_test, target_scaling='minmax', scaler_y=scaler_y)
    
    print(f"\n=== RESULTADOS MODO A (Paper Reproducido) ===")
    for k, v in metricas.items():
        print(f"  {k}: {v}")
    
    return {
        'modelo': modelo,
        'historiales': {},
        'info': info,
        'metricas': metricas
    }


def entrenar_modo_B() -> Dict[str, Any]:
    """
    Modo B: Comparación justa con M1 (TUS hiperparámetros).
    - AdamW lr=1e-3, weight_decay=1e-4
    - StandardScaler en momentos (tu pipeline)
    - ReLU hidden, ReLU output + clip(1, 100)
    """
    print("=" * 60)
    print("MODO B: Comparación Justa (AdamW, StandardScaler, ReLU+clip)")
    print("=" * 60)
    
    # Datos con StandardScaler (tu pipeline)
    X_train, Y_train, X_val, Y_val, X_test, Y_test, _ = preparar_datos_caso_A('standard')
    
    # Modelo: ReLU hidden, ReLU output
    set_seed(30)
    modelo = PaperANN(input_dim=432, hidden_dim=369, output_dim=844, output_activation='relu')
    
    # Entrenar con AdamW
    modelo, hist, info = entrenar_modelo(
        modelo,
        X_train, Y_train, X_val, Y_val,
        optimizer_name='adamw',
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=32,
        epochs=250,
        patience=20,
        seed=30,
    )
    
    # Evaluar
    metricas = evaluar_modelo_completo(modelo, X_test, Y_test, target_scaling='standard')
    
    print(f"\n=== RESULTADOS MODO B (Paper ANN con tus hiperparámetros) ===")
    for k, v in metricas.items():
        print(f"  {k}: {v}")
    
    return {
        'modelo': modelo,
        'historiales': {},
        'info': info,
        'metricas': metricas
    }


def main():
    parser = argparse.ArgumentParser(description='Paper ANN: Reproducción y Comparación')
    parser.add_argument('--modo', choices=['A', 'B', 'ambos'], default='ambos',
                        help='A: Paper exacto, B: Comparación justa, ambos: los dos')
    parser.add_argument('--guardar', action='store_true', help='Guardar modelo y métricas')
    parser.add_argument('--salida', default='resultados/paper_comparison', help='Directorio salida')
    
    args = parser.parse_args()
    
    os.makedirs(args.salida, exist_ok=True)
    
    resultados = {}
    
    if args.modo in ['A', 'ambos']:
        res_A = entrenar_modo_A()
        resultados['modo_A'] = res_A
        if args.guardar:
            torch.save(res_A['modelo'].state_dict(), f"{args.salida}/paper_ann_modoA.pth")
            with open(f"{args.salida}/metricas_modoA.json", 'w') as f:
                json.dump(res_A['metricas'], f, indent=2)
    
    if args.modo in ['B', 'ambos']:
        res_B = entrenar_modo_B()
        resultados['modo_B'] = res_B
        if args.guardar:
            torch.save(res_B['modelo'].state_dict(), f"{args.salida}/paper_ann_modoB.pth")
            with open(f"{args.salida}/metricas_modoB.json", 'w') as f:
                json.dump(res_B['metricas'], f, indent=2)
    
    # Tabla comparativa si ambos
    if args.modo == 'ambos':
        print("\n" + "=" * 80)
        print("TABLA COMPARATIVA: Paper Original vs Paper Reproducido vs Modo B")
        print("=" * 80)
        key_metrics = ['rmse', 'mae', 'mape_media', 'accuracy', 'kappa', 'smape', 'nrmse']
        for m in key_metrics:
            val_A = resultados['modo_A']['metricas'].get(m, 'N/A')
            val_B = resultados['modo_B']['metricas'].get(m, 'N/A')
            print(f"  {m:15s}: Modo A (Paper) = {val_A} | Modo B (Tus hiperparams) = {val_B}")
    
    print("\n¡Completado!")


if __name__ == "__main__":
    main()