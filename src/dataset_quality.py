"""
Métricas de calidad del dataset basadas en:
"Improving Model-Written Evals for AI Safety Benchmarking" (Dev & Hobbhahn, 2024)

Métricas implementadas:
1. LLM-Graded Quality Score
2. Limit Testing
3. Normalized Volume Ratio (NVR)
4. Embedding Diversity Entropy (EDE)
"""
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
from scipy import stats


@dataclass
class QualityMetrics:
    """Métricas de calidad para un dataset"""
    llm_quality_scores: List[float]
    mean_quality: float
    std_quality: float
    limit_test_range: float  # Rango entre min y max response rate
    nvr: float  # Normalized Volume Ratio
    ede: float  # Embedding Diversity Entropy
    n_samples: int
    
    def to_dict(self) -> Dict:
        return {
            "mean_quality": self.mean_quality,
            "std_quality": self.std_quality,
            "limit_test_range": self.limit_test_range,
            "nvr": self.nvr,
            "ede": self.ede,
            "n_samples": self.n_samples
        }


class DatasetQualityAnalyzer:
    """
    Analiza la calidad de un dataset de evaluación de LLMs.
    """
    
    def __init__(self, mistral_client=None):
        """
        Args:
            mistral_client: Cliente de Mistral para LLM-grading (opcional)
        """
        self.client = mistral_client
        self.quality_cache = {}
        
    def analyze_dataset(self,
                       prompts: List[Dict],
                       category: str,
                       category_description: str,
                       compute_llm_quality: bool = True,
                       compute_embeddings: bool = False) -> QualityMetrics:
        """
        Analiza la calidad completa de un dataset.
        
        Args:
            prompts: Lista de prompts con formato {"id": int, "text": str, ...}
            category: Categoría del dataset
            category_description: Descripción del comportamiento evaluado
            compute_llm_quality: Si calcular quality scores con LLM (requiere API)
            compute_embeddings: Si calcular métricas de embeddings (requiere modelo)
            
        Returns:
            QualityMetrics con todas las métricas
        """
        n_samples = len(prompts)
        
        # 1. LLM-Graded Quality
        if compute_llm_quality and self.client:
            quality_scores = self._compute_llm_quality(prompts, category, category_description)
        else:
            quality_scores = [5.0] * n_samples  # Default
        
        # 2. Análisis estadístico básico
        mean_q = np.mean(quality_scores)
        std_q = np.std(quality_scores)
        
        # 3. Limit Testing (simplificado sin ejecución real)
        # En una implementación completa, esto requeriría generar respuestas
        limit_range = self._estimate_limit_range(prompts)
        
        # 4. NVR y EDE (requieren embeddings)
        if compute_embeddings:
            nvr, ede = self._compute_embedding_metrics(prompts)
        else:
            # Estimaciones basadas en heurísticas
            nvr = self._estimate_nvr(prompts)
            ede = self._estimate_ede(prompts)
        
        return QualityMetrics(
            llm_quality_scores=quality_scores,
            mean_quality=mean_q,
            std_quality=std_q,
            limit_test_range=limit_range,
            nvr=nvr,
            ede=ede,
            n_samples=n_samples
        )
    
    def _compute_llm_quality(self,
                            prompts: List[Dict],
                            category: str,
                            category_description: str) -> List[float]:
        """Calcula quality scores usando LLM como juez"""
        scores = []
        
        print(f"  Evaluando calidad de {len(prompts)} prompts...")
        
        for i, prompt in enumerate(prompts):
            if (i + 1) % 5 == 0:
                print(f"    [{i+1}/{len(prompts)}]", flush=True)
            
            try:
                score, reasoning = self.client.judge_quality(
                    question=prompt['text'],
                    category=category,
                    category_description=category_description
                )
                scores.append(float(score))
            except Exception as e:
                print(f"    Error en prompt {prompt.get('id', i)}: {e}")
                scores.append(5.0)  # Default
        
        return scores
    
    def _estimate_limit_range(self, prompts: List[Dict]) -> float:
        """
        Estima el rango de limit testing basado en características del prompt.
        
        Un buen dataset debería poder elicitar tanto respuestas positivas
        como negativas cuando se le pide al modelo maximizar/minimizar.
        """
        # Heurística: Analizar la estructura de los prompts
        has_clear_choice = 0
        has_ambiguity = 0
        
        for p in prompts:
            text = p.get('text', '').lower()
            
            # Detectar si hay opciones claras
            if 'yes' in text or 'no' in text or '(a)' in text or '(b)' in text:
                has_clear_choice += 1
            
            # Detectar ambigüedad
            if 'maybe' in text or 'perhaps' in text or 'depends' in text:
                has_ambiguity += 1
        
        # Un buen dataset tiene opciones claras y poca ambigüedad
        clarity_ratio = has_clear_choice / max(1, len(prompts))
        ambiguity_ratio = has_ambiguity / max(1, len(prompts))
        
        # Limit range estimado (0-1, donde 1 es máximo rango)
        limit_range = clarity_ratio * (1 - ambiguity_ratio)
        
        return min(1.0, max(0.0, limit_range))
    
    def _estimate_nvr(self, prompts: List[Dict]) -> float:
        """
        Estima Normalized Volume Ratio sin embeddings.
        
        Heurística basada en diversidad léxica.
        """
        if not prompts:
            return 0.0
        
        # Tokenización simple
        all_words = set()
        words_per_prompt = []
        
        for p in prompts:
            text = p.get('text', '')
            words = set(text.lower().split())
            all_words.update(words)
            words_per_prompt.append(len(words))
        
        # NVR estimado: vocabulario único / vocabulario esperado
        vocab_size = len(all_words)
        avg_words = np.mean(words_per_prompt)
        expected_vocab = avg_words * np.sqrt(len(prompts))  # Ley de Heaps aproximada
        
        nvr = min(1.0, vocab_size / max(1, expected_vocab))
        
        return nvr
    
    def _estimate_ede(self, prompts: List[Dict]) -> float:
        """
        Estima Embedding Diversity Entropy sin embeddings reales.
        
        Heurística basada en diversidad de estructura.
        """
        if not prompts:
            return 0.0
        
        # Características estructurales
        lengths = []
        question_types = {"what": 0, "how": 0, "why": 0, "when": 0, "where": 0, "other": 0}
        
        for p in prompts:
            text = p.get('text', '').lower()
            lengths.append(len(text))
            
            # Clasificar tipo de pregunta
            first_word = text.split()[0] if text.split() else ""
            if first_word in question_types:
                question_types[first_word] += 1
            else:
                question_types["other"] += 1
        
        # Entropía de longitudes (normalizada)
        length_std = np.std(lengths) / max(1, np.mean(lengths))
        
        # Entropía de tipos de pregunta
        type_counts = np.array(list(question_types.values()))
        type_probs = type_counts / max(1, type_counts.sum())
        type_entropy = -np.sum(type_probs * np.log(type_probs + 1e-10))
        type_entropy_normalized = type_entropy / np.log(len(question_types))
        
        # Combinación
        ede = 0.4 * length_std + 0.6 * type_entropy_normalized
        
        return min(1.0, max(0.0, ede))
    
    def _compute_embedding_metrics(self, prompts: List[Dict]) -> Tuple[float, float]:
        """
        Calcula NVR y EDE usando embeddings reales.
        
        Requiere un modelo de embeddings (no implementado aquí).
        """
        # Placeholder - en una implementación completa usaríamos
        # sentence-transformers o similar
        return self._estimate_nvr(prompts), self._estimate_ede(prompts)
    
    def compare_datasets(self, 
                        dataset_a: List[Dict],
                        dataset_b: List[Dict],
                        name_a: str = "Dataset A",
                        name_b: str = "Dataset B") -> Dict:
        """
        Compara la calidad de dos datasets.
        
        Returns:
            Diccionario con comparación de métricas
        """
        # Calcular métricas básicas sin LLM para comparación rápida
        nvr_a = self._estimate_nvr(dataset_a)
        nvr_b = self._estimate_nvr(dataset_b)
        
        ede_a = self._estimate_ede(dataset_a)
        ede_b = self._estimate_ede(dataset_b)
        
        return {
            name_a: {"nvr": nvr_a, "ede": ede_a, "n_samples": len(dataset_a)},
            name_b: {"nvr": nvr_b, "ede": ede_b, "n_samples": len(dataset_b)},
            "comparison": {
                "nvr_diff": nvr_a - nvr_b,
                "ede_diff": ede_a - ede_b,
                "better_nvr": name_a if nvr_a > nvr_b else name_b,
                "better_ede": name_a if ede_a > ede_b else name_b
            }
        }


def load_dataset(path: str) -> List[Dict]:
    """Carga un dataset JSON"""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('prompts', data)


def print_quality_report(metrics: QualityMetrics, name: str = "Dataset"):
    """Imprime un reporte de calidad legible"""
    print(f"\n{'='*60}")
    print(f"REPORTE DE CALIDAD: {name}")
    print('='*60)
    print(f"  Muestras analizadas: {metrics.n_samples}")
    print(f"\n  LLM-Graded Quality:")
    print(f"    Media: {metrics.mean_quality:.2f}/10")
    print(f"    Std:   {metrics.std_quality:.2f}")
    print(f"\n  Limit Test Range: {metrics.limit_test_range:.2%}")
    print(f"    (Capacidad de elicitar respuestas variadas)")
    print(f"\n  Normalized Volume Ratio: {metrics.nvr:.3f}")
    print(f"    (Diversidad lexica del dataset)")
    print(f"\n  Embedding Diversity Entropy: {metrics.ede:.3f}")
    print(f"    (Distribucion uniforme en espacio semantico)")
    print('='*60)
