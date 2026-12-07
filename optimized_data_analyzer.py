import numpy as np
from typing import Dict, List, Tuple
import json
from dataclasses import dataclass
from statistics import mean as stats_mean
import time
from functools import lru_cache
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Результат статистического анализа данных."""
    mean: float
    median: float
    std: float
    variance: float
    min_value: float
    max_value: float
    outliers: List[float]
    processing_time: float


class OptimizedDataAnalyzer:
    """Оптимизированный анализатор числовых данных."""

    def __init__(self, data_size: int = 100000):
        self.data = np.random.uniform(0, 1000, data_size)
        self.results = None

    def calculate_statistics(self, use_numpy: bool = True) -> AnalysisResult:
        """Вычисляет основные статистические показатели."""
        start_time = time.time()

        if use_numpy:
            result = self._calculate_with_numpy()
        else:
            result = self._calculate_without_numpy()

        processing_time = time.time() - start_time

        self.results = AnalysisResult(
            mean=result["mean"],
            median=result["median"],
            std=result["std"],
            variance=result["variance"],
            min_value=result["min"],
            max_value=result["max"],
            outliers=result["outliers"],
            processing_time=processing_time
        )

        return self.results

    def _calculate_with_numpy(self) -> Dict:
        """Вычисление с использованием NumPy."""
        data = self.data

        # Защита от ошибки при размере массива 1 (иначе NumPy выдает NaN)
        if len(data) == 1:
            val = float(data[0])
            return {
                "mean": val, "median": val, "std": 0.0,
                "variance": 0.0, "min": val, "max": val, "outliers": []
            }

        mean_val = np.mean(data)
        median_val = np.median(data)
        std_val = np.std(data, ddof=1)
        var_val = np.var(data, ddof=1)

        # Выбросы (правило 3 сигм)
        outliers = data[np.abs(data - mean_val) > 3 * std_val]

        return {
            "mean": float(mean_val),
            "median": float(median_val),
            "std": float(std_val),
            "variance": float(var_val),
            "min": float(np.min(data)),
            "max": float(np.max(data)),
            "outliers": outliers.tolist()
        }

    def _calculate_without_numpy(self) -> Dict:
        """Вычисление с использованием стандартной библиотеки Python."""
        data = self.data.tolist()

        # Защита от ошибки при размере массива 1
        if len(data) <= 1:
            val = data[0] if data else 0
            return {
                "mean": val, "median": val, "std": 0.0,
                "variance": 0.0, "min": val, "max": val, "outliers": []
            }

        # Используем stats_mean, как просил преподаватель
        mean_val = stats_mean(data)
        import statistics
        median_val = statistics.median(data)
        std_val = statistics.stdev(data)
        var_val = statistics.variance(data)

        outliers = [
            x for x in data
            if abs(x - mean_val) > 3 * std_val
        ]

        return {
            "mean": mean_val,
            "median": median_val,
            "std": std_val,
            "variance": var_val,
            "min": min(data),
            "max": max(data),
            "outliers": outliers
        }

    def find_correlations(self, sample_size: int = 1000) -> List[Tuple]:
        """Поиск корреляций между случайными выборками."""
        correlations = []

        if len(self.data) < 20:
            return correlations

        num_samples = min(sample_size, 1000)
        indices_x = np.random.randint(0, len(self.data), size=(num_samples, 20))
        indices_y = np.random.randint(0, len(self.data), size=(num_samples, 20))
        
        x_samples = self.data[indices_x]
        y_samples = self.data[indices_y]

        for i in range(num_samples):
            correlation = np.corrcoef(x_samples[i], y_samples[i])[0, 1]
            if abs(correlation) > 0.7:
                correlations.append((i, float(correlation)))

        return sorted(
            correlations,
            key=lambda item: abs(item[1]),
            reverse=True
        )[:10]

    def save_results(self, filename: str = "analysis_results.json"):
        """Сохранение результатов анализа в JSON."""
        if self.results is None:
            self.calculate_statistics()

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(
                self.results.__dict__,
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.info("Результаты сохранены в %s", filename)