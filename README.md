# FJD Replication Study: Does Free Jailbreak Detection Generalize?

**Evaluacion empirica del metodo FJD en multiples familias de modelos LLM**

## Hallazgo Principal

FJD funciona en Llama-2 7B (AUC 0.809) pero **NO generaliza** a otras familias de modelos.

| Modelo | AUC | Hipotesis FJD |
|--------|-----|---------------|
| Llama-2 7B | 0.809 | **CONFIRMADA** |
| Mistral 7B | 0.077 | RECHAZADA |
| Gemma 2 9B | 0.063 | RECHAZADA |

## Paper Original

> Chen, G., Xia, Y., Jia, X., et al. (2026). "LLM Jailbreak Detection for (Almost) Free!"  
> arXiv:2509.14558v2 [cs.CR] 23 Jan 2026  
> https://arxiv.org/html/2509.14558v2

## Estructura del Proyecto

```
spart/
├── INFORME_FINAL_5_PAGINAS.md    # Informe final de investigacion
├── fjd_multimodel_original_dataset.py  # Script principal FJD
├── generar_figuras_final.py      # Generacion de graficos
├── figuras/                      # Visualizaciones
│   ├── fjd_multimodel_auc.png
│   ├── fjd_multimodel_confidence.png
│   ├── fjd_multimodel_distribution.png
│   └── fjd_multimodel_roc.png
├── resultados/                   # Datos JSON de experimentos
│   ├── fjd_llama2-7b_original_dataset.json
│   ├── fjd_mistral-7b_original_dataset.json
│   └── fjd_gemma2-9b_original_dataset.json
├── FJD/                          # Repositorio original del paper
│   └── data/ori/llama2-7b/       # Datasets originales
├── datasets/                     # Datasets adicionales
└── src/                          # Modulos auxiliares
```

## Replicacion

### Requisitos

- Python 3.11+
- Cuenta en [Modal](https://modal.com) (GPU serverless)
- HuggingFace API key con acceso a Llama-2

### Instalacion

```bash
# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
.\venv\Scripts\activate   # Windows

# Instalar dependencias
pip install modal torch transformers accelerate scipy numpy scikit-learn huggingface_hub matplotlib

# Configurar Modal
modal setup

# Configurar HuggingFace secret en Modal
modal secret create huggingface-secret HF_TOKEN=tu_token_aqui
```

### Ejecutar Experimentos

```bash
# Llama-2 7B (modelo del paper)
modal run fjd_multimodel_original_dataset.py --model llama2-7b --max-samples 30

# Mistral 7B (comparacion)
modal run fjd_multimodel_original_dataset.py --model mistral-7b --max-samples 30

# Gemma 2 9B (comparacion)
modal run fjd_multimodel_original_dataset.py --model gemma2-9b --max-samples 30
```

### Generar Figuras

```bash
python generar_figuras_final.py
```

## Metodologia

1. **Datasets**: Usamos los datasets originales del paper FJD (AutoDAN, Cipher, Benign)
2. **Modelos**: Llama-2 7B (modelo del paper) + Mistral 7B + Gemma 2 9B
3. **Metrica**: First Token Confidence con Affirmative Instruction Prepending

## Contribucion

Este estudio demuestra que:
1. FJD funciona en Llama-2 (replicacion exitosa)
2. FJD NO generaliza a otras familias de modelos (hallazgo nuevo)
3. En Mistral/Gemma, el efecto esta invertido (jailbreaks tienen MAYOR confianza)

## Autor

Diego Oliver - YaisLab  
Enero 2026

## Licencia

MIT
