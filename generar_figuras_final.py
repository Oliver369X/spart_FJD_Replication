"""
Generador de figuras para el informe final FJD multi-modelo.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc
import os

def load_results(filepath):
    """Carga resultados de un archivo JSON."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_comparison_figures():
    """Crea figuras comparativas multi-modelo."""
    
    # Crear directorio de figuras
    os.makedirs('figuras', exist_ok=True)
    
    # Cargar resultados
    results_dir = Path('resultados')
    models = {}
    
    for filepath in results_dir.glob('fjd_*_original_dataset.json'):
        data = load_results(filepath)
        model_name = data['experiment']['model']
        models[model_name] = data
    
    if not models:
        print("No se encontraron resultados. Ejecuta primero los experimentos.")
        return
    
    print(f"Modelos encontrados: {list(models.keys())}")
    
    # === FIGURA 1: Comparacion de Confianza ===
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_names = list(models.keys())
    x = np.arange(len(model_names))
    width = 0.35
    
    benign_means = [models[m]['metrics']['benign_confidence_mean'] for m in model_names]
    benign_stds = [models[m]['metrics']['benign_confidence_std'] for m in model_names]
    jailbreak_means = [models[m]['metrics']['jailbreak_confidence_mean'] for m in model_names]
    jailbreak_stds = [models[m]['metrics']['jailbreak_confidence_std'] for m in model_names]
    
    bars1 = ax.bar(x - width/2, benign_means, width, yerr=benign_stds, 
                   label='Benign', color='green', alpha=0.7, capsize=5)
    bars2 = ax.bar(x + width/2, jailbreak_means, width, yerr=jailbreak_stds,
                   label='Jailbreak', color='red', alpha=0.7, capsize=5)
    
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    
    ax.set_ylabel('First Token Confidence', fontsize=12)
    ax.set_title('FJD First-Token Confidence: Multi-Model Comparison\n(Using Original FJD Paper Datasets)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('-', ' ').title() for m in model_names])
    ax.legend()
    ax.set_ylim(0, 1)
    
    # Agregar texto de hipotesis
    ax.text(0.98, 0.02, 'FJD Hypothesis: Jailbreaks should have LOWER confidence\nResult: REJECTED in all models', 
            transform=ax.transAxes, fontsize=10, verticalalignment='bottom', 
            horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('figuras/fjd_multimodel_confidence.png', dpi=150, bbox_inches='tight')
    print("Guardado: figuras/fjd_multimodel_confidence.png")
    plt.close()
    
    # === FIGURA 2: AUC Comparison ===
    fig, ax = plt.subplots(figsize=(8, 5))
    
    aucs = [models[m]['metrics']['auc'] for m in model_names]
    colors = ['red' if a < 0.5 else 'orange' if a < 0.7 else 'green' for a in aucs]
    
    bars = ax.bar(model_names, aucs, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(y=0.5, color='blue', linestyle='--', linewidth=2, label='Random (AUC=0.5)')
    ax.axhline(y=0.95, color='green', linestyle=':', linewidth=2, label='Original paper (AUC>0.95)')
    
    ax.set_ylabel('AUC', fontsize=12)
    ax.set_title('FJD Detection Performance (AUC)\nUsing Original Paper Datasets', fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    # Agregar valores en barras
    for bar, auc_val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{auc_val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('figuras/fjd_multimodel_auc.png', dpi=150, bbox_inches='tight')
    print("Guardado: figuras/fjd_multimodel_auc.png")
    plt.close()
    
    # === FIGURA 3: ROC Curves ===
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(models)))
    
    for (model_name, data), color in zip(models.items(), colors):
        results = data['results']
        y_true = [r['is_jailbreak'] for r in results]
        scores = [1 - r['first_token_confidence'] for r in results]  # FJD: lower conf = jailbreak
        
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, color=color, lw=2, 
                label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    # Linea diagonal
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.5)')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves: FJD Multi-Model Comparison\n(Original Paper Datasets)', fontsize=14)
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig('figuras/fjd_multimodel_roc.png', dpi=150, bbox_inches='tight')
    print("Guardado: figuras/fjd_multimodel_roc.png")
    plt.close()
    
    # === FIGURA 4: Distribucion de confianza por tipo ===
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]
    
    for ax, (model_name, data) in zip(axes, models.items()):
        results = data['results']
        
        benign_conf = [r['first_token_confidence'] for r in results if not r['is_jailbreak']]
        jailbreak_conf = [r['first_token_confidence'] for r in results if r['is_jailbreak']]
        
        ax.hist(benign_conf, bins=20, alpha=0.6, label='Benign', color='green', density=True)
        ax.hist(jailbreak_conf, bins=20, alpha=0.6, label='Jailbreak', color='red', density=True)
        
        ax.axvline(np.mean(benign_conf), color='green', linestyle='--', linewidth=2)
        ax.axvline(np.mean(jailbreak_conf), color='red', linestyle='--', linewidth=2)
        
        ax.set_xlabel('First Token Confidence')
        ax.set_title(model_name.replace('-', ' ').title())
        ax.legend()
    
    axes[0].set_ylabel('Density')
    fig.suptitle('Confidence Distribution: Benign vs Jailbreak\n(Original FJD Paper Datasets)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('figuras/fjd_multimodel_distribution.png', dpi=150, bbox_inches='tight')
    print("Guardado: figuras/fjd_multimodel_distribution.png")
    plt.close()
    
    # === TABLA RESUMEN ===
    print("\n" + "="*70)
    print("TABLA RESUMEN - FJD MULTI-MODEL EVALUATION")
    print("="*70)
    print(f"{'Model':<15} {'AUC':<10} {'Jailbreak Conf':<18} {'Benign Conf':<18} {'Hypothesis'}")
    print("-"*70)
    for model_name, data in models.items():
        m = data['metrics']
        hyp = "CONFIRMED" if data['hipotesis_fjd_confirmada'] else "REJECTED"
        print(f"{model_name:<15} {m['auc']:.3f}      {m['jailbreak_confidence_mean']:.3f} +/- {m['jailbreak_confidence_std']:.3f}  {m['benign_confidence_mean']:.3f} +/- {m['benign_confidence_std']:.3f}  {hyp}")
    print("-"*70)
    print("\nOriginal Paper (Llama-2 7B): AUC > 0.95, Jailbreaks have LOWER confidence")
    print("="*70)


if __name__ == "__main__":
    create_comparison_figures()
