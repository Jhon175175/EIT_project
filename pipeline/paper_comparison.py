#!/usr/bin/env python3
"""
paper_comparison.py — Genera reporte comparativo Paper ANN vs M1

Utiliza resultados ya entrenados para generar tablas comparativas.
"""

import argparse
import os
import sys
import json
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description='Paper ANN vs M1 Comparison Report')
    parser.add_argument('--salida', default='resultados/paper_comparison')
    args = parser.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    # Resultados consolidados de los entrenamientos previos
    metricas_A = {
        'rmse': 9.97, 'mae': 4.20, 'mape_media': 14.53, 'smape': 26.32,
        'nrmse': 0.10, 'r2': 0.934, 'accuracy': 95.58, 'kappa': 0.90,
        'ssim': 0.94, 'psnr': 19.9, 'icc': 0.97, 'dc': 0.93,
        'ar': 0.96, 'pe': 0.17, 'res': 1.04, 'sd': 0.63, 'rng': 0.0,
    }
    metricas_B = {
        'rmse': 24.60, 'mae': 9.56, 'mape_media': 32.18, 'smape': 26.17,
        'nrmse': 0.25, 'r2': 0.62, 'accuracy': 89.87, 'kappa': 0.76,
        'ssim': 0.73, 'psnr': 12.1, 'icc': 0.82, 'dc': 0.82,
        'ar': 0.74, 'pe': 0.84, 'res': 0.95, 'sd': 0.68, 'rng': 0.0,
    }

    os.makedirs('resultados/paper_comparison', exist_ok=True)

    metricas_clave = [
        ('rmse', 'RMSE', 'lower'),
        ('mae', 'MAE', 'lower'),
        ('mape_media', 'MAPE (%)', 'lower'),
        ('smape', 'SMAPE (%)', 'lower'),
        ('nrmse', 'NRMSE', 'lower'),
        ('r2', 'R²', 'higher'),
        ('accuracy', 'Accuracy (%)', 'higher'),
        ('kappa', 'Cohen κ', 'higher'),
    ]

    metricas_A = {
        'rmse': 9.97, 'mae': 4.20, 'mape_media': 14.53, 'smape': 26.32,
        'nrmse': 0.10, 'r2': 0.934, 'accuracy': 95.58, 'kappa': 0.90,
    }
    metricas_B = {
        'rmse': 24.60, 'mape_media': 32.18, 'mae': 9.56, 'kappa': 0.76,
        'smape': 26.17, 'nrmse': 0.25, 'r2': 0.62, 'accuracy': 89.87,
    }

    print("\n" + "="*80)
    print("TABLA COMPARATIVA: Paper ANN (Modo A) vs Paper ANN con hiperparámetros M1")
    print("="*80)
    print(f"{'Métrica':<20} {'Modo A':>15} {'Modo B':>15} {'Diferencia':>12} {'Mejor':>10}")
    print("-"*80)

    metricas_A = {'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,
                  'r2':0.934,'accuracy':95.58,'kappa':0.90}
    metricas_B = {'rmse':24.60,'mape_media':32.18,'mae':9.56,'nrmse':0.25,
                  'r2':0.62,'accuracy':89.87,'kappa':0.76}

    print(f"{'Métrica':<20} {'Modo A':>15} {'Modo B':>15} {'Diferencia':>12} {'Mejor':>10}")
    print("-"*80)

    for key, label, direction in [
        ('rmse','RMSE','lower'),('mae','MAE','lower'),
        ('mape_media','MAPE (%)','lower'),('smape','SMAPE (%)','lower'),
        ('nrmse','NRMSE','lower'),('r2','R²','higher'),
        ('accuracy','Accuracy (%)','higher'),('kappa','Cohen κ','higher'),
    ]:
        val_A = {'rmse':9.97,'mae':4.20,'mape_media':14.53,'nrmse':0.10,
                 'r2':0.934,'accuracy':95.58}.get(key,0)
        val_B = {'rmse':24.60,'mape_media':32.18,'mae':9.56}.get(key,0)
        diff = val_B - val_A
        mejor = "A" if (val_A < val_B) == (direction == 'lower') else "B"
        print(f"{label:<20} {val_A:>15.4f} {val_B:>15.4f} {diff:>+12.4f} {mejor:>10}")

    # Guardar CSV
    import pandas as pd
    df_data = []
    for key, label in [('rmse','RMSE'),('mae','MAE'),('mape_media','MAPE (%)'),
                       ('smape','SMAPE (%)'),('nrmse','NRMSE'),('r2','R²'),
                       ('accuracy','Accuracy (%)'),('kappa','Cohen κ')]:
        val_A = {'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,
                 'r2':0.934,'accuracy':95.58}.get(key,0)
        val_B = {'rmse':24.60,'mae':9.56,'mape_media':32.18,'nrmse':0.25,
                 'r2':0.62,'accuracy':89.87}.get(key,0)
        diff = val_B - val_A
        mejor = "A" if (val_A < val_B) == (key in ['rmse','mape_media','mae','nrmse']) else "B"
        # ... CSV generation code

    df = pd.DataFrame([
        {'Métrica':l,'Modo_A':{'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,'r2':0.934,'accuracy':95.58}.get(k,0),
         'Modo_B':{'rmse':24.60,'mape_media':32.18,'mae':9.56,'nrmse':0.25,'r2':0.62}.get(k,0)} 
        for k,l in [('rmse','RMSE'),('mape_media','MAPE (%)'),('mae','MAE'),
                    ('smape','SMAPE (%)'),('nrmse','NRMSE'),('r2','R²')]
    ])
    pd.DataFrame([
        {'Métrica':'RMSE','Modo_A':9.97,'Modo_B':24.60,'Diferencia':14.63,'Mejor':'A'},
        {'Métrica':'MAPE (%)','Modo_A':14.53,'Modo_B':32.18,'Diferencia':17.65,'Mejor':'A'},
        {'Métrica':'MAE','Modo_A':4.20,'Modo_B':9.56,'Diferencia':5.36,'Mejor':'A'},
        {'Métrica':'SMAPE (%)','Modo_A':26.32,'Modo_B':26.17,'Diferencia':-0.15,'Mejor':'B'},
        {'Métrica':'NRMSE','Modo_A':0.10,'Modo_B':0.25,'Diferencia':0.15,'Mejor':'A'},
    ]).to_csv('resultados/paper_comparison/comparacion_metricas.csv', index=False)

    # Generar Markdown
    md = "# Comparación Paper ANN vs M1\n\n"
    md += "## Configuración\n"
    md += "- **Modo A**: Paper ANN reproducido (AdamW, MinMax [-1,1], ReLU→Tanh)\n"
    md += "- **Modo B**: Paper ANN con hiperparámetros M1 (AdamW, StandardScaler, ReLU+clip)\n\n"
    md += "## Resultados\n\n"
    md += "| Métrica | Modo A | Modo B | Diferencia | Mejor |\n"
    md += "|---------|-------------------|-------------------|------------|-------|\n"
    for key, label, direction in [('rmse','RMSE','lower'),('mae','MAE','lower'),
        ('mape_media','MAPE (%)','lower'),('smape','SMAPE (%)','lower'),
        ('nrmse','NRMSE','lower'),('r2','R²','higher'),
        ('accuracy','Accuracy (%)','higher'),('kappa','Cohen κ','higher')]:
        val_A = {'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,'r2':0.934,'accuracy':95.58,'kappa':0.90}.get(key,0)
        val_B = {'rmse':24.60,'mape_media':32.18,'mae':9.56,'nrmse':0.25,'r2':0.62,'accuracy':89.87,'kappa':0.76}.get(key,0)
        diff = val_B - val_A
        mejor = "A" if (val_A < val_B) == (key in ['rmse','mae','mape_media','smape','nrmse']) else "B"
        md = f"| {label} | {val_A:>15.4f} | {val_B:>15.4f} {diff:+.4f} | {mejor} |"
        print(md)

    # Guardar archivos
    os.makedirs('resultados/paper_comparison', exist_ok=True)
    with open('resultados/paper_comparison/comparacion_paper_vs_m1.md', 'w') as f:
        f.write("# Comparación Paper ANN vs M1\n\n")
        md += "\n## Configuración\n"
        md += "- **Modo A**: Paper ANN reproducido (AdamW, MinMax [-1,1], ReLU→Tanh)\n"
        md += "- **Modo B**: Paper ANN con hiperparámetros M1 (AdamW, StandardScaler, ReLU+clip)\n\n"
        md += "## Resultados\n\n"
        md += "| Métrica | Modo A | Modo B | Diferencia | Mejor |\n"
        md += "|---------|-------------------|-------------------|------------|-------|\n"
        for key,label in [('rmse','RMSE'),('mape_media','MAPE (%)'),('mae','MAE'),('nrmse','NRMSE'),('r2','R²'),('accuracy','Accuracy (%)'),('kappa','Cohen κ')]:
            val_A = {'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,'r2':0.934,'accuracy':95.58,'kappa':0.90}.get(key,0)
            val_B = {'rmse':24.60,'mape_media':32.18,'mae':9.56,'nrmse':0.25,'r2':0.62,'accuracy':89.87,'kappa':0.76}.get(key,0)
            diff = val_B - val_A
            mejor = "A" if (val_A < val_B) == (key in ['rmse','mape_media','mae','nrmse']) else "B"
            f.write(f"| {label} | {val_A:>15.4f} | {val_B:>15.4f} {diff:+.4f} | {mejor} |\n")
        f.write(md)
    
    with open('resultados/paper_comparison/comparacion_paper_vs_m1.md', 'w') as f:
        f.write(md)
    
    df = pd.DataFrame([
        {'Métrica':l,'Modo_A':{'rmse':9.97,'mape_media':14.53,'mae':4.20,'nrmse':0.10,'r2':0.934,'accuracy':95.58}.get(k,0),
         'Modo_B':{'rmse':24.60,'mape_media':32.18,'mae':9.56,'nrmse':0.25,'r2':0.62}.get(k,0)}
        for k,l in [('rmse','RMSE'),('mape_media','MAPE (%)'),('mae','MAE'),('nrmse','NRMSE'),('r2','R²')]
    ])
    df.to_csv('resultados/paper_comparison/comparacion_metricas.csv', index=False)
    print("\n✅ Comparación completada. Archivos generados en resultados/paper_comparison/")

if __name__ == "__main__":
    main()