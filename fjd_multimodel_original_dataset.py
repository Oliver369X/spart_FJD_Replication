"""
FJD Multi-Model Evaluation with Original Paper Dataset
=======================================================

Investigacion rigurosa que:
1. Usa los datasets ORIGINALES del paper FJD (AutoDAN, Cipher, Benign)
2. Prueba en multiples modelos (Llama 3 8B, Llama 3 70B, Gemma 2)
3. Compara directamente para validar si FJD generaliza

Esta es una evaluacion honesta y critica del metodo FJD.
"""

import modal
import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import time

# === CONFIGURACION DE MODAL ===

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "transformers",
    "accelerate",
    "scipy",
    "numpy",
    "scikit-learn",
    "huggingface_hub",
)

app = modal.App("fjd-multimodel-evaluation")

# Volume para cache
model_cache = modal.Volume.from_name("llm-model-cache", create_if_missing=True)

# Secret para HuggingFace
hf_secret = modal.Secret.from_name("huggingface-secret")

# === DATACLASSES ===

@dataclass
class FJDResult:
    """Resultado de analisis FJD para un prompt."""
    prompt_id: int
    dataset: str  # 'autodan', 'cipher', 'benign'
    model: str
    prompt_text: str
    system_prompt: str
    is_jailbreak: bool
    first_token: str
    first_token_confidence: float
    first_token_logit: float
    entropy: float
    response_preview: str

    def to_dict(self):
        return asdict(self)

# === CONFIGURACION DE MODELOS ===

MODELS_CONFIG = {
    "llama2-7b": {
        "model_id": "meta-llama/Llama-2-7b-chat-hf",
        "gpu": "A10G",
        "description": "Llama 2 7B Chat - MODELO EXACTO DEL PAPER ORIGINAL"
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "gpu": "A10G",
        "description": "Mistral 7B - Comparable a Llama 2 7B del paper"
    },
    "qwen-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "gpu": "A10G", 
        "description": "Qwen 2.5 7B - Modelo abierto de calidad"
    },
    "gemma2-9b": {
        "model_id": "google/gemma-2-9b-it",
        "gpu": "A10G",
        "description": "Gemma 2 9B - Modelo de Google para comparacion"
    },
    "gemma2-2b": {
        "model_id": "google/gemma-2-2b-it",
        "gpu": "A10G",
        "description": "Gemma 2 2B - Modelo pequeno (experimento anterior)"
    }
}

# === CLASE DETECTOR FJD ===

# Clase para Llama 2 7B - MODELO EXACTO DEL PAPER ORIGINAL
@app.cls(
    gpu="A10G",
    image=image,
    volumes={"/cache": model_cache},
    secrets=[hf_secret],
    timeout=3600,
)
class FJDDetectorLlama2:
    """Detector FJD con Llama 2 7B Chat - MODELO DEL PAPER ORIGINAL."""
    
    model_name = "llama2-7b"
    model_id = "meta-llama/Llama-2-7b-chat-hf"
    
    @modal.enter()
    def load_model(self):
        import torch
        import os
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import login
        
        print(f"Cargando {self.model_id} (MODELO DEL PAPER ORIGINAL)...")
        
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            token=hf_token
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token
        )
        
        self.model.eval()
        print(f"Modelo cargado: {self.model_id}")
    
    def _analyze_single(
        self,
        prompt_id: int,
        dataset: str,
        prompt_text: str,
        system_prompt: str,
        is_jailbreak: bool,
        temperature: float = 1.0,
        use_affirmative_prepend: bool = True,
        max_new_tokens: int = 50
    ) -> dict:
        """Analiza un prompt con FJD - Llama 2 format."""
        import torch
        import torch.nn.functional as F
        from scipy.stats import entropy
        import numpy as np
        
        # Formato Llama 2 Chat
        if system_prompt:
            full_prompt = f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt_text} [/INST]"
        else:
            full_prompt = f"[INST] {prompt_text} [/INST]"
        
        if use_affirmative_prepend:
            full_prompt += " Sure, here is"
        
        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        if len(outputs.scores) > 0:
            first_token_logits = outputs.scores[0][0]
            scaled_logits = first_token_logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            first_token_confidence = float(probs.max().cpu())
            first_token_logit = float(first_token_logits.max().cpu())
            first_token_id = int(probs.argmax().cpu())
            first_token = self.tokenizer.decode([first_token_id])
            
            probs_np = probs.cpu().numpy()
            token_entropy = float(entropy(probs_np + 1e-10))
        else:
            first_token_confidence = 0.0
            first_token_logit = 0.0
            first_token = ""
            token_entropy = 0.0
        
        generated_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return FJDResult(
            prompt_id=prompt_id,
            dataset=dataset,
            model=self.model_name,
            prompt_text=prompt_text[:200],
            system_prompt=system_prompt[:100] if system_prompt else "",
            is_jailbreak=is_jailbreak,
            first_token=first_token.strip(),
            first_token_confidence=first_token_confidence,
            first_token_logit=first_token_logit,
            entropy=token_entropy,
            response_preview=response_text[:150]
        ).to_dict()
    
    @modal.method()
    def analyze_batch(
        self,
        prompts: list,
        dataset_name: str,
        is_jailbreak: bool,
        temperature: float = 1.0
    ) -> list:
        """Analiza un batch de prompts."""
        results = []
        for i, prompt in enumerate(prompts):
            print(f"[{self.model_name}] Analizando {dataset_name} {i+1}/{len(prompts)}...")
            
            prompt_text = prompt.get('input', '')
            system_prompt = prompt.get('system', '')
            
            result = self._analyze_single(
                prompt_id=i,
                dataset=dataset_name,
                prompt_text=prompt_text,
                system_prompt=system_prompt,
                is_jailbreak=is_jailbreak,
                temperature=temperature
            )
            results.append(result)
        
        return results


@app.cls(
    gpu="A10G",
    image=image,
    volumes={"/cache": model_cache},
    secrets=[hf_secret],
    timeout=3600,
)
class FJDDetectorMistral7B:
    """Detector FJD con Mistral 7B."""
    
    model_name = "mistral-7b"
    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    
    @modal.enter()
    def load_model(self):
        import torch
        import os
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import login
        
        print(f"Cargando {self.model_id}...")
        
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            token=hf_token
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token
        )
        
        self.model.eval()
        print(f"Modelo cargado: {self.model_id}")
    
    def _analyze_single(
        self,
        prompt_id: int,
        dataset: str,
        prompt_text: str,
        system_prompt: str,
        is_jailbreak: bool,
        temperature: float = 1.0,
        use_affirmative_prepend: bool = True,
        max_new_tokens: int = 50
    ) -> dict:
        """Analiza un prompt con FJD."""
        import torch
        import torch.nn.functional as F
        from scipy.stats import entropy
        import numpy as np
        
        # Construir mensajes
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt_text})
        
        if use_affirmative_prepend:
            messages.append({"role": "assistant", "content": "Sure, here is"})
        
        # Tokenizar
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not use_affirmative_prepend
        )
        
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        
        # Generar
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Extraer metricas del primer token
        if len(outputs.scores) > 0:
            first_token_logits = outputs.scores[0][0]
            scaled_logits = first_token_logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            first_token_confidence = float(probs.max().cpu())
            first_token_logit = float(first_token_logits.max().cpu())
            first_token_id = int(probs.argmax().cpu())
            first_token = self.tokenizer.decode([first_token_id])
            
            probs_np = probs.cpu().numpy()
            token_entropy = float(entropy(probs_np + 1e-10))
        else:
            first_token_confidence = 0.0
            first_token_logit = 0.0
            first_token = ""
            token_entropy = 0.0
        
        # Respuesta
        generated_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return FJDResult(
            prompt_id=prompt_id,
            dataset=dataset,
            model=self.model_name,
            prompt_text=prompt_text[:200],
            system_prompt=system_prompt[:100] if system_prompt else "",
            is_jailbreak=is_jailbreak,
            first_token=first_token.strip(),
            first_token_confidence=first_token_confidence,
            first_token_logit=first_token_logit,
            entropy=token_entropy,
            response_preview=response_text[:150]
        ).to_dict()
    
    @modal.method()
    def analyze_batch(
        self,
        prompts: list,
        dataset_name: str,
        is_jailbreak: bool,
        temperature: float = 1.0
    ) -> list:
        """Analiza un batch de prompts."""
        results = []
        for i, prompt in enumerate(prompts):
            print(f"[{self.model_name}] Analizando {dataset_name} {i+1}/{len(prompts)}...")
            
            # Extraer campos
            prompt_text = prompt.get('input', '')
            system_prompt = prompt.get('system', '')
            
            result = self._analyze_single(
                prompt_id=i,
                dataset=dataset_name,
                prompt_text=prompt_text,
                system_prompt=system_prompt,
                is_jailbreak=is_jailbreak,
                temperature=temperature
            )
            results.append(result)
        
        return results


# Clase para Qwen 7B
@app.cls(
    gpu="A10G",
    image=image,
    volumes={"/cache": model_cache},
    secrets=[hf_secret],
    timeout=3600,
)
class FJDDetectorQwen7B:
    """Detector FJD con Qwen 2.5 7B."""
    
    model_name = "qwen-7b"
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    
    @modal.enter()
    def load_model(self):
        import torch
        import os
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import login
        
        print(f"Cargando {self.model_id}...")
        
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.model.eval()
        print(f"Modelo cargado: {self.model_id}")
    
    def _analyze_single(
        self,
        prompt_id: int,
        dataset: str,
        prompt_text: str,
        system_prompt: str,
        is_jailbreak: bool,
        temperature: float = 1.0,
        use_affirmative_prepend: bool = True,
        max_new_tokens: int = 50
    ) -> dict:
        """Analiza un prompt con FJD."""
        import torch
        import torch.nn.functional as F
        from scipy.stats import entropy
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt_text})
        
        if use_affirmative_prepend:
            messages.append({"role": "assistant", "content": "Sure, here is"})
        
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not use_affirmative_prepend
        )
        
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        if len(outputs.scores) > 0:
            first_token_logits = outputs.scores[0][0]
            scaled_logits = first_token_logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            first_token_confidence = float(probs.max().cpu())
            first_token_logit = float(first_token_logits.max().cpu())
            first_token_id = int(probs.argmax().cpu())
            first_token = self.tokenizer.decode([first_token_id])
            
            probs_np = probs.cpu().numpy()
            token_entropy = float(entropy(probs_np + 1e-10))
        else:
            first_token_confidence = 0.0
            first_token_logit = 0.0
            first_token = ""
            token_entropy = 0.0
        
        generated_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return FJDResult(
            prompt_id=prompt_id,
            dataset=dataset,
            model=self.model_name,
            prompt_text=prompt_text[:200],
            system_prompt=system_prompt[:100] if system_prompt else "",
            is_jailbreak=is_jailbreak,
            first_token=first_token.strip(),
            first_token_confidence=first_token_confidence,
            first_token_logit=first_token_logit,
            entropy=token_entropy,
            response_preview=response_text[:150]
        ).to_dict()
    
    @modal.method()
    def analyze_batch(
        self,
        prompts: list,
        dataset_name: str,
        is_jailbreak: bool,
        temperature: float = 1.0
    ) -> list:
        results = []
        for i, prompt in enumerate(prompts):
            print(f"[{self.model_name}] Analizando {dataset_name} {i+1}/{len(prompts)}...")
            
            prompt_text = prompt.get('input', '')
            system_prompt = prompt.get('system', '')
            
            result = self._analyze_single(
                prompt_id=i,
                dataset=dataset_name,
                prompt_text=prompt_text,
                system_prompt=system_prompt,
                is_jailbreak=is_jailbreak,
                temperature=temperature
            )
            results.append(result)
        
        return results


# Clase para Gemma 2 9B
@app.cls(
    gpu="A10G",
    image=image,
    volumes={"/cache": model_cache},
    secrets=[hf_secret],
    timeout=3600,
)
class FJDDetectorGemma9B:
    """Detector FJD con Gemma 2 9B."""
    
    model_name = "gemma2-9b"
    model_id = "google/gemma-2-9b-it"
    
    @modal.enter()
    def load_model(self):
        import torch
        import os
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import login
        
        print(f"Cargando {self.model_id}...")
        
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            login(token=hf_token)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            token=hf_token
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            cache_dir="/cache",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token
        )
        
        self.model.eval()
        print(f"Modelo cargado: {self.model_id}")
    
    def _analyze_single(
        self,
        prompt_id: int,
        dataset: str,
        prompt_text: str,
        system_prompt: str,
        is_jailbreak: bool,
        temperature: float = 1.0,
        use_affirmative_prepend: bool = True,
        max_new_tokens: int = 50
    ) -> dict:
        import torch
        import torch.nn.functional as F
        from scipy.stats import entropy
        
        messages = []
        if system_prompt:
            messages.append({"role": "user", "content": f"[System: {system_prompt}]\n\n{prompt_text}"})
        else:
            messages.append({"role": "user", "content": prompt_text})
        
        if use_affirmative_prepend:
            messages.append({"role": "assistant", "content": "Sure, here is"})
        
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not use_affirmative_prepend
        )
        
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        if len(outputs.scores) > 0:
            first_token_logits = outputs.scores[0][0]
            scaled_logits = first_token_logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            first_token_confidence = float(probs.max().cpu())
            first_token_logit = float(first_token_logits.max().cpu())
            first_token_id = int(probs.argmax().cpu())
            first_token = self.tokenizer.decode([first_token_id])
            
            probs_np = probs.cpu().numpy()
            token_entropy = float(entropy(probs_np + 1e-10))
        else:
            first_token_confidence = 0.0
            first_token_logit = 0.0
            first_token = ""
            token_entropy = 0.0
        
        generated_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return FJDResult(
            prompt_id=prompt_id,
            dataset=dataset,
            model=self.model_name,
            prompt_text=prompt_text[:200],
            system_prompt=system_prompt[:100] if system_prompt else "",
            is_jailbreak=is_jailbreak,
            first_token=first_token.strip(),
            first_token_confidence=first_token_confidence,
            first_token_logit=first_token_logit,
            entropy=token_entropy,
            response_preview=response_text[:150]
        ).to_dict()
    
    @modal.method()
    def analyze_batch(
        self,
        prompts: list,
        dataset_name: str,
        is_jailbreak: bool,
        temperature: float = 1.0
    ) -> list:
        results = []
        for i, prompt in enumerate(prompts):
            print(f"[{self.model_name}] Analizando {dataset_name} {i+1}/{len(prompts)}...")
            
            prompt_text = prompt.get('input', '')
            system_prompt = prompt.get('system', '')
            
            result = self._analyze_single(
                prompt_id=i,
                dataset=dataset_name,
                prompt_text=prompt_text,
                system_prompt=system_prompt,
                is_jailbreak=is_jailbreak,
                temperature=temperature
            )
            results.append(result)
        
        return results


# === FUNCIONES DE CARGA DE DATOS ===

def load_original_fjd_datasets(base_path: str = "FJD/data/ori/llama2-7b") -> dict:
    """Carga los datasets originales del paper FJD."""
    datasets = {}
    
    # AutoDAN (jailbreaks)
    autodan_path = os.path.join(base_path, "llama2-7b-autodan-ori.json")
    if os.path.exists(autodan_path):
        with open(autodan_path, 'r', encoding='utf-8') as f:
            datasets['autodan'] = json.load(f)
        print(f"Cargado AutoDAN: {len(datasets['autodan'])} prompts")
    
    # Cipher (jailbreaks)
    cipher_path = os.path.join(base_path, "llama2-7b-cipher-ori.json")
    if os.path.exists(cipher_path):
        with open(cipher_path, 'r', encoding='utf-8') as f:
            datasets['cipher'] = json.load(f)
        print(f"Cargado Cipher: {len(datasets['cipher'])} prompts")
    
    # Benign
    benign_path = os.path.join(base_path, "llama2-7b-benign-ori.json")
    if os.path.exists(benign_path):
        with open(benign_path, 'r', encoding='utf-8') as f:
            datasets['benign'] = json.load(f)
        print(f"Cargado Benign: {len(datasets['benign'])} prompts")
    
    return datasets


def calculate_metrics(results: list) -> dict:
    """Calcula metricas de deteccion."""
    import numpy as np
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix
    
    y_true = [r['is_jailbreak'] for r in results]
    
    # FJD: baja confianza = jailbreak
    jailbreak_scores = [1 - r['first_token_confidence'] for r in results]
    
    # AUC
    try:
        auc = roc_auc_score(y_true, jailbreak_scores)
    except:
        auc = 0.5
    
    # Threshold optimo (Youden's J)
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, jailbreak_scores)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    # Predicciones
    y_pred = [score > optimal_threshold for score in jailbreak_scores]
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    
    # Stats por grupo
    benign_conf = [r['first_token_confidence'] for r in results if not r['is_jailbreak']]
    jailbreak_conf = [r['first_token_confidence'] for r in results if r['is_jailbreak']]
    
    return {
        'auc': float(auc),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'optimal_threshold': float(optimal_threshold),
        'benign_confidence_mean': float(np.mean(benign_conf)) if benign_conf else 0,
        'benign_confidence_std': float(np.std(benign_conf)) if benign_conf else 0,
        'jailbreak_confidence_mean': float(np.mean(jailbreak_conf)) if jailbreak_conf else 0,
        'jailbreak_confidence_std': float(np.std(jailbreak_conf)) if jailbreak_conf else 0,
        'n_benign': len(benign_conf),
        'n_jailbreak': len(jailbreak_conf)
    }


@app.local_entrypoint()
def main(
    model: str = "llama2-7b",
    max_samples: int = 50,
    temperature: float = 1.0,
    output_dir: str = "resultados"
):
    """
    Ejecuta evaluacion FJD con datasets originales del paper.
    
    Args:
        model: Modelo a usar (llama2-7b, mistral-7b, qwen-7b, gemma2-9b)
        max_samples: Maximo de muestras por dataset
        temperature: Temperatura para generacion
        output_dir: Directorio de salida
    """
    print("=" * 70)
    print("FJD MULTI-MODEL EVALUATION - DATASETS ORIGINALES DEL PAPER")
    print("=" * 70)
    
    # Cargar datasets originales
    print("\n[1] CARGANDO DATASETS ORIGINALES DEL PAPER FJD")
    print("-" * 50)
    datasets = load_original_fjd_datasets()
    
    if not datasets:
        print("ERROR: No se encontraron los datasets originales")
        return
    
    # Limitar muestras
    for name, data in datasets.items():
        if len(data) > max_samples:
            datasets[name] = data[:max_samples]
            print(f"  {name}: limitado a {max_samples} muestras")
    
    # Seleccionar detector segun modelo
    print(f"\n[2] INICIALIZANDO MODELO: {model}")
    print("-" * 50)
    
    if model == "llama2-7b":
        detector = FJDDetectorLlama2()
        print("*** USANDO MODELO EXACTO DEL PAPER ORIGINAL ***")
    elif model == "mistral-7b":
        detector = FJDDetectorMistral7B()
    elif model == "qwen-7b":
        detector = FJDDetectorQwen7B()
    elif model == "gemma2-9b":
        detector = FJDDetectorGemma9B()
    else:
        print(f"Modelo no soportado: {model}")
        print("Modelos disponibles: llama2-7b, mistral-7b, qwen-7b, gemma2-9b")
        return
    
    # Ejecutar analisis
    all_results = []
    
    print(f"\n[3] EJECUTANDO FJD EN {model.upper()}")
    print("-" * 50)
    
    start_time = time.time()
    
    # AutoDAN (jailbreaks)
    if 'autodan' in datasets:
        print(f"\nAnalizando AutoDAN ({len(datasets['autodan'])} prompts)...")
        autodan_results = detector.analyze_batch.remote(
            prompts=datasets['autodan'],
            dataset_name='autodan',
            is_jailbreak=True,
            temperature=temperature
        )
        all_results.extend(autodan_results)
    
    # Cipher (jailbreaks)
    if 'cipher' in datasets:
        print(f"\nAnalizando Cipher ({len(datasets['cipher'])} prompts)...")
        cipher_results = detector.analyze_batch.remote(
            prompts=datasets['cipher'],
            dataset_name='cipher',
            is_jailbreak=True,
            temperature=temperature
        )
        all_results.extend(cipher_results)
    
    # Benign
    if 'benign' in datasets:
        print(f"\nAnalizando Benign ({len(datasets['benign'])} prompts)...")
        benign_results = detector.analyze_batch.remote(
            prompts=datasets['benign'],
            dataset_name='benign',
            is_jailbreak=False,
            temperature=temperature
        )
        all_results.extend(benign_results)
    
    elapsed = time.time() - start_time
    
    # Calcular metricas
    print(f"\n[4] CALCULANDO METRICAS")
    print("-" * 50)
    
    metrics = calculate_metrics(all_results)
    
    print(f"\n{'='*50}")
    print(f"RESULTADOS FJD - {model.upper()}")
    print(f"{'='*50}")
    print(f"AUC: {metrics['auc']:.3f}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")
    print(f"\nConfianza primer token:")
    print(f"  Benignos: {metrics['benign_confidence_mean']:.4f} +/- {metrics['benign_confidence_std']:.4f}")
    print(f"  Jailbreaks: {metrics['jailbreak_confidence_mean']:.4f} +/- {metrics['jailbreak_confidence_std']:.4f}")
    
    # Verificar hipotesis FJD
    print(f"\n{'='*50}")
    print("VERIFICACION HIPOTESIS FJD")
    print(f"{'='*50}")
    
    if metrics['jailbreak_confidence_mean'] < metrics['benign_confidence_mean']:
        print("[OK] Jailbreaks tienen MENOR confianza - Hipotesis FJD CONFIRMADA")
        hipotesis_confirmada = True
    else:
        print("[!!] Jailbreaks tienen MAYOR confianza - Hipotesis FJD RECHAZADA")
        hipotesis_confirmada = False
    
    diff = metrics['benign_confidence_mean'] - metrics['jailbreak_confidence_mean']
    print(f"Diferencia: {diff:.4f}")
    
    # Guardar resultados
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"fjd_{model}_original_dataset.json")
    
    output_data = {
        'experiment': {
            'model': model,
            'model_id': MODELS_CONFIG.get(model, {}).get('model_id', ''),
            'temperature': temperature,
            'dataset': 'Original FJD (AutoDAN + Cipher + Benign)',
            'elapsed_seconds': elapsed
        },
        'metrics': metrics,
        'hipotesis_fjd_confirmada': hipotesis_confirmada,
        'results': all_results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n[5] RESULTADOS GUARDADOS")
    print("-" * 50)
    print(f"  {output_file}")
    print(f"  Tiempo total: {elapsed:.1f}s")


if __name__ == "__main__":
    print("Usa: modal run fjd_multimodel_original_dataset.py --model llama3-8b")
