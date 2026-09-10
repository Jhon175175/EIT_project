#!/usr/bin/env python3
"""
imagen_metrics.py - Métricas EIT estándar (GREIT + Estructural)
Basado en literatura verificada: Adler et al. (2009), Grychtol et al. (2016),
Tanyu et al. (2023), Wu et al. (2021), Rixen et al. (2023)

Referencias clave:
- GREIT: Adler et al., Physiol. Meas. 30 (2009) S35-S55
- SSIM/PSNR: skimage.metrics documentation
- ICC/DC: papers recientes de DL+EIT (2020-2025)
"""

import numpy as np
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from scipy.stats import pearsonr
from skimage.draw import disk


# =============================================================================
# MÉTRICAS GREIT (Geometría + Contraste)
# Referencias: Adler et al. (2009), Grychtol et al. (2016), Gagnon et al. (2015)
# =============================================================================

def amplitude_response(sigma_real, sigma_pred, threshold=40.0):
    """
    AR: ratio de conductividad total predicha vs real en región del objeto.
    
    Fórmula: AR = Σ(σ_pred[obj]) / Σ(σ_real[obj])
    Ideal: 1.0
    
    Referencia: Adler et al. (2009), Eq. 18; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    ar = sigma_pred[mask_real].sum() / sigma_real[mask_real].sum()
    return ar


def position_error(sigma_real, sigma_pred, threshold=40.0, domain_radius=16.0):
    """
    PE: error normalizado en la posición del centroide.
    
    Fórmula: PE = ||c_pred - c_real|| / R
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 19; Grychtol et al. (2016); Rixen et al. (2023)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    y_idx, x_idx = np.indices(sigma_real.shape)
    
    cx_real = (x_idx[mask_real] * sigma_real[mask_real]).sum() / sigma_real[mask_real].sum()
    cy_real = (y_idx[mask_real] * sigma_real[mask_real]).sum() / sigma_real[mask_real].sum()
    
    cx_pred = (x_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    cy_pred = (y_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    
    pe = np.sqrt((cx_pred - cx_real)**2 + (cy_pred - cy_real)**2) / domain_radius
    return pe


def resolution(sigma_real, sigma_pred, threshold=40.0):
    """
    RES: ratio de tamaños (área) del objeto reconstruido vs real.
    
    Fórmula: RES = √(A_pred / A_real)
    Ideal: 1.0
    
    Referencia: Adler et al. (2009), Eq. 20; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    area_real = mask_real.sum()
    area_pred = mask_pred.sum()
    
    res = np.sqrt(area_pred / area_real)
    return res


def shape_deformation(sigma_pred, threshold=40.0):
    """
    SD: deformación de forma respecto a círculo equivalente.
    
    Fórmula: SD = 1 - (|A_pred ∩ A_círculo| / |A_pred|)
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 21; Grychtol et al. (2016); Rixen et al. (2023)
    """
    mask_pred = sigma_pred > threshold
    
    y_idx, x_idx = np.indices(sigma_pred.shape)
    cy = (y_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    cx = (x_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    
    area_pred = mask_pred.sum()
    radius_eq = np.sqrt(area_pred / np.pi)
    
    mask_circle = np.zeros_like(sigma_pred, dtype=bool)
    rr, cc = disk((cy, cx), radius_eq, shape=sigma_pred.shape)
    mask_circle[rr, cc] = True
    
    intersection = np.logical_and(mask_pred, mask_circle).sum()
    sd = 1.0 - intersection / area_pred
    return sd


def ringing(sigma_real, sigma_pred, threshold=40.0):
    """
    RNG: artefactos de signo opuesto fuera del objeto.
    
    Fórmula: RNG = Σ(|σ_pred[outside_negative]|) / Σ(σ_pred[obj])
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 22; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    
    outside_negative = np.logical_and(~mask_real, sigma_pred < 0)
    ringing_sum = np.abs(sigma_pred[outside_negative]).sum()
    
    object_sum = sigma_pred[mask_real].sum()
    
    rng = ringing_sum / object_sum if object_sum > 0 else 0.0
    return rng


# =============================================================================
# MÉTRICAS ESTRUCTURALES (Similitud de Imagen)
# Referencias: Tanyu et al. (2023), Wu et al. (2021), papers 2020-2025
# =============================================================================

def structural_similarity_index(sigma_real, sigma_pred, data_range=99.0):
    """
    SSIM: índice de similitud estructural (0-1, mejor=1).
    
    Fórmula: SSIM(x,y) = [(2μ_xμ_y + C₁)(2σ_xy + C₂)] / [(μ_x² + μ_y² + C₁)(σ_x² + σ_y² + C₂)]
    
    Referencia: Wang et al. (2004); usado en Tanyu et al. (2023), Wu et al. (2021)
    Librería: skimage.metrics.structural_similarity()
    Documentación: [https://scikit-image.org/docs/stable/api/skimage.metrics.html](https://scikit-image.org/docs/stable/api/skimage.metrics.html)
    """
    ssim = structural_similarity(sigma_real, sigma_pred, data_range=data_range)
    return ssim


def peak_signal_to_noise_ratio(sigma_real, sigma_pred, data_range=99.0):
    """
    PSNR: relación señal-ruido pico (dB, mejor=mayor).
    
    Fórmula: PSNR = 10·log₁₀(MAX_σ² / MSE)
    
    Referencia: Usado en Tanyu et al. (2023), Wu et al. (2021), varios papers 2023-2025
    Librería: skimage.metrics.peak_signal_noise_ratio()
    Documentación: [https://scikit-image.org/docs/stable/api/skimage.metrics.html](https://scikit-image.org/docs/stable/api/skimage.metrics.html)
    """
    psnr = peak_signal_noise_ratio(sigma_real, sigma_pred, data_range=data_range)
    return psnr


def image_correlation_coefficient(sigma_real, sigma_pred):
    """
    ICC: correlación de Pearson entre píxeles (-1 a 1, mejor=1).
    
    Fórmula: ICC = Σ[(x_i - x̄)(y_i - ȳ)] / √[Σ(x_i - x̄)² Σ(y_i - ȳ)²]
    
    Referencia: Usado en Wu et al. (2021), Tanyu et al. (2023)
    Librería: scipy.stats.pearsonr()
    """
    icc, _ = pearsonr(sigma_real.flatten(), sigma_pred.flatten())
    return icc


def dice_coefficient(sigma_real, sigma_pred, threshold=40.0):
    """
    DC: coeficiente de Dice para regiones binarizadas (0-1, mejor=1).
    
    Fórmula: DC = 2|A ∩ B| / (|A| + |B|)
    
    Referencia: Usado en Tanyu et al. (2023) para evaluación justa DL vs analítico
    Librería: Implementación manual (trivial)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    intersection = np.logical_and(mask_real, mask_pred).sum()
    dc = 2.0 * intersection / (mask_real.sum() + mask_pred.sum())
    return dc


def smape_metric(sigma_real, sigma_pred):
    """
    SMAPE: Symmetric Mean Absolute Percentage Error.
    
    Fórmula: SMAPE = 100 * mean(2 * |pred - real| / (|pred| + |real|))
    Rango: 0-200%
    Ideal: 0%
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = (np.abs(sigma_pred) + np.abs(sigma_real)) / 2.0
        smape = np.where(denominator > 0, np.abs(sigma_pred - sigma_real) / denominator, 0)
    return np.mean(smape) * 100


def nrmse_metric(sigma_real, sigma_pred):
    """
    NRMSE: Normalized Root Mean Square Error.
    
    Fórmula: NRMSE = RMSE / (σ_max - σ_min) = RMSE / 99
    Ideal: 0
    """
    rmse = np.sqrt(np.mean((sigma_pred - sigma_real) ** 2))
    return rmse / 99.0


# =============================================================================
# FUNCIÓN MAESTRA (calcula todas las métricas de una vez)
# =============================================================================

def compute_all_metrics(sigma_real, sigma_pred, threshold=40.0, data_range=99.0, domain_radius=16.0):
    """
    Calcula las 11 métricas EIT estándar para un escenario.
    
    Parámetros:
    -----------
    sigma_real : np.ndarray 2D
        Conductividad real (ground truth)
    sigma_pred : np.ndarray 2D
        Conductividad predicha (reconstrucción)
    threshold : float, default=40.0
        Umbral para binarización (objeto vs background)
    data_range : float, default=99.0
        Rango de datos para SSIM/PSNR (σ_max - σ_min = 100 - 1)
    domain_radius : float, default=16.0
        Radio del dominio para normalizar PE (ej. 16 para malla 32×32)
    
    Returns:
    --------
    dict : {
        'AR': float,   # Ideal: 1.0
        'PE': float,   # Ideal: 0.0
        'RES': float,  # Ideal: 1.0
        'SD': float,   # Ideal: 0.0
        'RNG': float,  # Ideal: 0.0
        'SSIM': float, # Ideal: 1.0
        'PSNR': float, # Ideal: mayor (típicamente 25-35 dB)
        'ICC': float,  # Ideal: 1.0
        'DC': float,   # Ideal: 1.0
        'SMAPE': float, # Ideal: 0%
        'NRMSE': float, # Ideal: 0
    }
    
    Referencias:
    ------------
    - GREIT: Adler et al. (2009), Grychtol et al. (2016)
    - SSIM/PSNR: Tanyu et al. (2023), Wu et al. (2021)
    - ICC/DC: papers recientes de DL+EIT (2020-2025)
    """
    metrics = {
        # GREIT
        'AR': amplitude_response(sigma_real, sigma_pred, threshold=threshold),
        'PE': position_error(sigma_real, sigma_pred, threshold=threshold, domain_radius=domain_radius),
        'RES': resolution(sigma_real, sigma_pred, threshold=threshold),
        'SD': shape_deformation(sigma_pred, threshold=threshold),
        'RNG': ringing(sigma_real, sigma_pred, threshold=threshold),
        
        # Estructural
        'SSIM': structural_similarity_index(sigma_real, sigma_pred, data_range=data_range),
        'PSNR': peak_signal_to_noise_ratio(sigma_real, sigma_pred, data_range=data_range),
        'ICC': image_correlation_coefficient(sigma_real, sigma_pred),
        'DC': dice_coefficient(sigma_real, sigma_pred, threshold=threshold),
        
        # Normalizadas (sin threshold, 844 elementos)
        'SMAPE': smape_metric(sigma_real, sigma_pred),
        'NRMSE': nrmse_metric(sigma_real, sigma_pred),
    }
    
    return metrics


# =============================================================================
# MÉTRICAS GREIT (Geometría + Contraste)
# Referencias: Adler et al. (2009), Grychtol et al. (2016), Gagnon et al. (2015)
# =============================================================================

def amplitude_response(sigma_real, sigma_pred, threshold=40.0):
    """
    AR: ratio de conductividad total predicha vs real en región del objeto.
    
    Fórmula: AR = Σ(σ_pred[obj]) / Σ(σ_real[obj])
    Ideal: 1.0
    
    Referencia: Adler et al. (2009), Eq. 18; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    ar = sigma_pred[mask_real].sum() / sigma_real[mask_real].sum()
    return ar


def position_error(sigma_real, sigma_pred, threshold=40.0, domain_radius=16.0):
    """
    PE: error normalizado en la posición del centroide.
    
    Fórmula: PE = ||c_pred - c_real|| / R
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 19; Grychtol et al. (2016); Rixen et al. (2023)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    y_idx, x_idx = np.indices(sigma_real.shape)
    
    cx_real = (x_idx[mask_real] * sigma_real[mask_real]).sum() / sigma_real[mask_real].sum()
    cy_real = (y_idx[mask_real] * sigma_real[mask_real]).sum() / sigma_real[mask_real].sum()
    
    cx_pred = (x_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    cy_pred = (y_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    
    pe = np.sqrt((cx_pred - cx_real)**2 + (cy_pred - cy_real)**2) / domain_radius
    return pe


def resolution(sigma_real, sigma_pred, threshold=40.0):
    """
    RES: ratio de tamaños (área) del objeto reconstruido vs real.
    
    Fórmula: RES = √(A_pred / A_real)
    Ideal: 1.0
    
    Referencia: Adler et al. (2009), Eq. 20; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    area_real = mask_real.sum()
    area_pred = mask_pred.sum()
    
    res = np.sqrt(area_pred / area_real)
    return res


def shape_deformation(sigma_pred, threshold=40.0):
    """
    SD: deformación de forma respecto a círculo equivalente.
    
    Fórmula: SD = 1 - (|A_pred ∩ A_círculo| / |A_pred|)
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 21; Grychtol et al. (2016); Rixen et al. (2023)
    """
    mask_pred = sigma_pred > threshold
    
    y_idx, x_idx = np.indices(sigma_pred.shape)
    cy = (y_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    cx = (x_idx[mask_pred] * sigma_pred[mask_pred]).sum() / sigma_pred[mask_pred].sum()
    
    area_pred = mask_pred.sum()
    radius_eq = np.sqrt(area_pred / np.pi)
    
    mask_circle = np.zeros_like(sigma_pred, dtype=bool)
    rr, cc = disk((cy, cx), radius_eq, shape=sigma_pred.shape)
    mask_circle[rr, cc] = True
    
    intersection = np.logical_and(mask_pred, mask_circle).sum()
    sd = 1.0 - intersection / area_pred
    return sd


def ringing(sigma_real, sigma_pred, threshold=40.0):
    """
    RNG: artefactos de signo opuesto fuera del objeto.
    
    Fórmula: RNG = Σ(|σ_pred[outside_negative]|) / Σ(σ_pred[obj])
    Ideal: 0.0
    
    Referencia: Adler et al. (2009), Eq. 22; Grychtol et al. (2016)
    """
    mask_real = sigma_real > threshold
    
    outside_negative = np.logical_and(~mask_real, sigma_pred < 0)
    ringing_sum = np.abs(sigma_pred[outside_negative]).sum()
    
    object_sum = sigma_pred[mask_real].sum()
    
    rng = ringing_sum / object_sum if object_sum > 0 else 0.0
    return rng


# =============================================================================
# MÉTRICAS ESTRUCTURALES (Similitud de Imagen)
# Referencias: Tanyu et al. (2023), Wu et al. (2021), papers 2020-2025
# =============================================================================

def structural_similarity_index(sigma_real, sigma_pred, data_range=99.0):
    """
    SSIM: índice de similitud estructural (0-1, mejor=1).
    
    Fórmula: SSIM(x,y) = [(2μ_xμ_y + C₁)(2σ_xy + C₂)] / [(μ_x² + μ_y² + C₁)(σ_x² + σ_y² + C₂)]
    
    Referencia: Wang et al. (2004); usado en Tanyu et al. (2023), Wu et al. (2021)
    Librería: skimage.metrics.structural_similarity()
    Documentación: [https://scikit-image.org/docs/stable/api/skimage.metrics.html](https://scikit-image.org/docs/stable/api/skimage.metrics.html)
    """
    ssim = structural_similarity(sigma_real, sigma_pred, data_range=data_range)
    return ssim


def peak_signal_to_noise_ratio(sigma_real, sigma_pred, data_range=99.0):
    """
    PSNR: relación señal-ruido pico (dB, mejor=mayor).
    
    Fórmula: PSNR = 10·log₁₀(MAX_σ² / MSE)
    
    Referencia: Usado en Tanyu et al. (2023), Wu et al. (2021), varios papers 2023-2025
    Librería: skimage.metrics.peak_signal_noise_ratio()
    Documentación: [https://scikit-image.org/docs/stable/api/skimage.metrics.html](https://scikit-image.org/docs/stable/api/skimage.metrics.html)
    """
    psnr = peak_signal_noise_ratio(sigma_real, sigma_pred, data_range=data_range)
    return psnr


def image_correlation_coefficient(sigma_real, sigma_pred):
    """
    ICC: correlación de Pearson entre píxeles (-1 a 1, mejor=1).
    
    Fórmula: ICC = Σ[(x_i - x̄)(y_i - ȳ)] / √[Σ(x_i - x̄)² Σ(y_i - ȳ)²]
    
    Referencia: Usado en Wu et al. (2021), Tanyu et al. (2023)
    Librería: scipy.stats.pearsonr()
    """
    icc, _ = pearsonr(sigma_real.flatten(), sigma_pred.flatten())
    return icc


def dice_coefficient(sigma_real, sigma_pred, threshold=40.0):
    """
    DC: coeficiente de Dice para regiones binarizadas (0-1, mejor=1).
    
    Fórmula: DC = 2|A ∩ B| / (|A| + |B|)
    
    Referencia: Usado en Tanyu et al. (2023) para evaluación justa DL vs analítico
    Librería: Implementación manual (trivial)
    """
    mask_real = sigma_real > threshold
    mask_pred = sigma_pred > threshold
    
    intersection = np.logical_and(mask_real, mask_pred).sum()
    dc = 2.0 * intersection / (mask_real.sum() + mask_pred.sum())
    return dc


def smape_metric(sigma_real, sigma_pred):
    """
    SMAPE: Symmetric Mean Absolute Percentage Error.
    
    Fórmula: SMAPE = 100 * mean(2 * |pred - real| / (|pred| + |real|))
    Rango: 0-200%
    Ideal: 0%
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = (np.abs(sigma_pred) + np.abs(sigma_real)) / 2.0
        smape = np.where(denominator > 0, np.abs(sigma_pred - sigma_real) / denominator, 0)
    return np.mean(smape) * 100


def nrmse_metric(sigma_real, sigma_pred):
    """
    NRMSE: Normalized Root Mean Square Error.
    
    Fórmula: NRMSE = RMSE / (σ_max - σ_min) = RMSE / 99
    Ideal: 0
    """
    rmse = np.sqrt(np.mean((sigma_pred - sigma_real) ** 2))
    return rmse / 99.0
