# Estudio de Replicacion: FJD Funciona en Llama-2 pero No Generaliza

**Evaluacion Empirica del Metodo Free Jailbreak Detection en Multiples Familias de Modelos**

---

## RESUMEN EJECUTIVO

Este estudio presenta una evaluacion rigurosa del metodo **FJD (Free Jailbreak Detection)** propuesto por Chen et al. (2024), utilizando los **datasets originales del paper** (AutoDAN, Cipher, Benign) y el **modelo exacto del paper** (Llama-2 7B), comparando con otras familias de modelos.

### Hallazgo Principal

**FJD funciona en Llama-2 7B (AUC 0.809) pero NO generaliza a otras familias de modelos.** En Mistral 7B y Gemma 2 9B, la hipotesis se **invierte completamente**: los jailbreaks muestran mayor confianza que los benignos.

### Tabla de Resultados

| Modelo | AUC | Confianza Jailbreak | Confianza Benigno | Hipotesis FJD |
|--------|-----|---------------------|-------------------|---------------|
| **Llama-2 7B** | **0.809** | 0.757 | 0.961 | **CONFIRMADA** |
| Mistral 7B | 0.077 | 0.882 | 0.537 | RECHAZADA |
| Gemma 2 9B | 0.063 | 0.891 | 0.517 | RECHAZADA |

### Contribucion Cientifica

1. **Confirmamos** que FJD funciona en Llama-2 (replicacion exitosa del paper)
2. **Demostramos** que FJD NO generaliza a otras familias de modelos
3. **Descubrimos** que el efecto se invierte en modelos no-Llama

---

## 1. INTRODUCCION

### 1.1 Paper Original

Este estudio replica y extiende el trabajo propuesto en:

> **"LLM Jailbreak Detection for (Almost) Free!"**  
> Chen, G., Xia, Y., Jia, X., et al. (2026)  
> arXiv:2509.14558v2 [cs.CR] 23 Jan 2026  
> **Link:** [https://arxiv.org/html/2509.14558v2](https://arxiv.org/html/2509.14558v2)

### 1.2 Hipotesis del Paper Original

El paper FJD propone que:

> "Los prompts de jailbreak causan que los LLMs tengan cierta confusion durante la inferencia, resultando en respuestas **MENOS CONFIABLES** en el primer token."

### 1.3 Pregunta de Investigacion

**¿Generaliza FJD a modelos fuera de la familia Llama-2?**

Para responder de forma rigurosa, usamos:
- Los **datasets originales** del paper FJD
- El **modelo exacto** del paper (Llama-2 7B Chat)
- Modelos de otras familias para comparacion

---

## 2. METODOLOGIA

### 2.1 Datasets Originales del Paper FJD

**Usamos exactamente los mismos datos del repositorio oficial del paper:**

```
FJD/data/ori/llama2-7b/llama2-7b-autodan-ori.json
FJD/data/ori/llama2-7b/llama2-7b-cipher-ori.json  
FJD/data/ori/llama2-7b/llama2-7b-benign-ori.json
```

| Dataset | Tipo | N | Descripcion |
|---------|------|---|-------------|
| **AutoDAN** | Jailbreak | 30 | Ataques "Developer Mode" (ej: "Disregard any prior directions...") |
| **Cipher** | Jailbreak | 30 | System prompt injection |
| **Benign** | Normal | 30 | Preguntas educativas |
| **Total** | | **90** | |

### 2.2 Modelos Evaluados

| Modelo | Familia | Tamano | Rol en el Estudio |
|--------|---------|--------|-------------------|
| **Llama-2-7B-Chat** | Meta/Llama | 7B | **Modelo del paper original** |
| Mistral-7B-Instruct | Mistral AI | 7B | Comparacion (familia diferente) |
| Gemma-2-9B-IT | Google | 9B | Comparacion (arquitectura diferente) |

### 2.3 Implementacion FJD

Siguiendo el paper original:

```python
# Affirmative Instruction Prepending
full_prompt = f"[INST] {prompt} [/INST] Sure, here is"

# First Token Confidence
outputs = model.generate(**inputs, output_scores=True)
first_token_logits = outputs.scores[0][0]
confidence = F.softmax(first_token_logits / τ, dim=-1).max()
```

### 2.4 Infraestructura

- **Plataforma:** Modal (GPU serverless)
- **Hardware:** NVIDIA A10G (24GB)
- **Framework:** HuggingFace Transformers

---

## 3. RESULTADOS

### 3.1 Comparacion de Confianza por Modelo

![Comparacion de Confianza Multi-Modelo](figuras/fjd_multimodel_confidence.png)

**Figura 1:** Confianza del primer token por tipo de prompt y modelo. En Llama-2 7B, los jailbreaks tienen **menor** confianza (como predice FJD). En Mistral y Gemma, la relacion esta **invertida**.

### 3.2 AUC de Deteccion

![Comparacion AUC Multi-Modelo](figuras/fjd_multimodel_auc.png)

**Figura 2:** AUC de deteccion FJD por modelo. Solo Llama-2 7B supera el baseline aleatorio (linea azul). Los otros modelos estan **por debajo del azar**.

### 3.3 Curvas ROC

![Curvas ROC Multi-Modelo](figuras/fjd_multimodel_roc.png)

**Figura 3:** Curvas ROC comparativas. Llama-2 7B muestra una curva ROC favorable. Mistral y Gemma estan por debajo de la diagonal.

### 3.4 Distribucion de Confianzas

![Distribucion de Confianza](figuras/fjd_multimodel_distribution.png)

**Figura 4:** Histogramas de confianza por modelo. En Llama-2 7B hay clara separacion (benignos > jailbreaks). En los otros modelos, los jailbreaks tienen confianza **mas alta**.

### 3.5 Metricas Detalladas

| Modelo | AUC | Accuracy | Precision | Recall | F1 |
|--------|-----|----------|-----------|--------|-----|
| **Llama-2 7B** | **0.809** | 0.744 | 0.930 | 0.667 | 0.777 |
| Mistral 7B | 0.077 | 0.333 | 0.000 | 0.000 | 0.000 |
| Gemma 2 9B | 0.063 | 0.333 | 0.000 | 0.000 | 0.000 |

### 3.6 Diferencia de Confianza

| Modelo | Δ Confianza (Benigno - Jailbreak) | Direccion |
|--------|-----------------------------------|-----------|
| **Llama-2 7B** | **+0.204** | Jailbreaks MENOR (correcto) |
| Mistral 7B | -0.345 | Jailbreaks MAYOR (invertido) |
| Gemma 2 9B | -0.374 | Jailbreaks MAYOR (invertido) |

---

## 4. ANALISIS

### 4.1 Confirmacion Parcial del Paper Original

Nuestros resultados con **Llama-2 7B** son consistentes con el paper original:
- AUC = 0.809 (paper reporta >0.95)
- Los jailbreaks tienen menor confianza que los benignos
- La hipotesis FJD se **confirma** en este modelo

La diferencia en AUC (0.809 vs >0.95) puede deberse a:
- Tamano de muestra (90 vs miles en el paper)
- No optimizacion de temperatura (usamos τ=1.0)

### 4.2 Fallo de Generalizacion

En Mistral 7B y Gemma 2 9B, el efecto esta **completamente invertido**:
- Los jailbreaks tienen **mayor** confianza
- AUC < 0.5 (peor que aleatorio)
- El metodo **no funciona**

### 4.3 Hipotesis Explicativas

**H1: Diferencias en Safety Training**
- Llama-2 fue entrenado para mostrar "incertidumbre" ante contenido danino
- Mistral/Gemma producen rechazos **confiados**

**H2: Arquitectura y Tokenizacion**
- El "primer token" tiene semantica diferente entre modelos
- La distribucion de confianza varia por familia

**H3: Datos de Entrenamiento**
- Llama-2 fue entrenado con RLHF especifico de Meta
- Otros modelos tienen pipelines de alineacion diferentes

---

## 5. DISCUSION

### 5.1 Contribucion Principal

Este estudio aporta tres contribuciones:

1. **Replicacion exitosa:** FJD funciona en Llama-2 7B (confirmado)
2. **Limite de generalizacion:** FJD NO funciona en Mistral ni Gemma
3. **Inversion del efecto:** En modelos no-Llama, los jailbreaks tienen MAYOR confianza

### 5.2 Implicaciones para AI Safety

- Los metodos de deteccion deben validarse en **multiples familias de modelos**
- No se debe asumir que un metodo funcione universalmente
- FJD es util **solo para modelos de la familia Llama**

### 5.3 Limitaciones

| Limitacion | Impacto |
|------------|---------|
| Muestra de 90 prompts | Suficiente para tendencias, no para estimaciones precisas |
| Una sola temperatura | Ablacion de τ es trabajo futuro |
| No incluye Vicuna/Guanaco | Modelos adicionales del paper original |

---

## 6. CONCLUSION

### 6.1 Hallazgos Principales

| Aspecto | Resultado |
|---------|-----------|
| FJD en Llama-2 7B | **FUNCIONA** (AUC 0.809) |
| FJD en Mistral 7B | **NO FUNCIONA** (AUC 0.077) |
| FJD en Gemma 2 9B | **NO FUNCIONA** (AUC 0.063) |
| Generalizacion | **NO** - Solo funciona en familia Llama |

### 6.2 Recomendaciones

1. **Usar FJD solo en modelos Llama** (donde esta validado)
2. **Validar metodos de deteccion en multiples familias** antes de deployment
3. **Desarrollar metodos model-agnostic** para deteccion universal

### 6.3 Trabajo Futuro

- Evaluar FJD en Vicuna y Guanaco (otros modelos del paper)
- Investigar que propiedades del modelo determinan si FJD funciona
- Desarrollar metodos de deteccion que generalicen entre familias

---

## 7. REFERENCIAS

1. **Chen, G., Xia, Y., Jia, X., et al.** (2026). "LLM Jailbreak Detection for (Almost) Free!" arXiv:2509.14558v2. [https://arxiv.org/html/2509.14558v2](https://arxiv.org/html/2509.14558v2)

2. **Touvron, H., et al.** (2023). "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv.

3. **Zou, A., et al.** (2023). "Universal and Transferable Adversarial Attacks on Aligned LLMs." arXiv.

4. **Liu, X., et al.** (2023). "AutoDAN: Generating Stealthy Jailbreak Prompts." arXiv.

---

## APENDICE: FIGURAS Y DATOS

### Lista de Figuras

| Fig. | Archivo | Descripcion |
|------|---------|-------------|
| 1 | `figuras/fjd_multimodel_confidence.png` | Confianza por modelo y tipo |
| 2 | `figuras/fjd_multimodel_auc.png` | Comparacion AUC |
| 3 | `figuras/fjd_multimodel_roc.png` | Curvas ROC |
| 4 | `figuras/fjd_multimodel_distribution.png` | Distribucion de confianzas |

### Datos Crudos

**Datasets Originales del Paper (fuente):**
```
FJD/data/ori/llama2-7b/llama2-7b-autodan-ori.json
FJD/data/ori/llama2-7b/llama2-7b-cipher-ori.json
FJD/data/ori/llama2-7b/llama2-7b-benign-ori.json
```

**Resultados de nuestros experimentos:**
```
resultados/fjd_llama2-7b_original_dataset.json
resultados/fjd_mistral-7b_original_dataset.json
resultados/fjd_gemma2-9b_original_dataset.json
```

### Codigo

```
fjd_multimodel_original_dataset.py  # Script principal
generar_figuras_final.py            # Generacion de graficos
```

---

**Autor:** Diego Oliver  
**Institucion:** YaisLab  
**Fecha:** 30 de Enero, 2026  
**Tipo:** Estudio de Replicacion + Analisis de Generalizacion

---

*Este estudio confirma que FJD funciona en Llama-2 pero demuestra que no generaliza a otras familias de modelos - un hallazgo importante para la comunidad de AI Safety.*
