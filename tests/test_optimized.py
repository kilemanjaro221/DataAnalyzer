import pytest
import numpy as np
import json
import os
from optimized_data_analyzer import OptimizedDataAnalyzer, AnalysisResult


def test_initialization():
    """Проверка инициализации анализатора."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    # В нашем коде размер данных хранится в массиве self.data
    assert len(analyzer.data) == 100
    assert analyzer.results is None


def test_data_generation():
    """Проверка, что данные действительно генерируются."""
    analyzer = OptimizedDataAnalyzer(data_size=50)
    assert isinstance(analyzer.data, np.ndarray)
    assert not np.isnan(analyzer.data).any() # Проверка на отсутствие пустых значений


def test_data_range():
    """Проверка диапазона сгенерированных данных (от 0 до 1000)."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    assert np.all(analyzer.data >= 0)
    assert np.all(analyzer.data <= 1000)


def test_statistics_type():
    """Проверка, что метод возвращает объект AnalysisResult."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    result = analyzer.calculate_statistics()
    assert isinstance(result, AnalysisResult)


def test_statistics_fields():
    """Проверка корректности вычисленных полей."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    result = analyzer.calculate_statistics()
    
    assert result.mean >= 0
    # Исправлено: используем min_value и max_value, как в нашем коде
    assert result.min_value <= result.max_value
    assert result.variance >= 0
    assert result.std >= 0


def test_mean_and_median():
    """Проверка, что среднее и медиана находятся в разумных пределах."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    result = analyzer.calculate_statistics()
    assert 0 <= result.mean <= 1000
    assert 0 <= result.median <= 1000


def test_min_max_range():
    """Проверка минимального и максимального значений."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    result = analyzer.calculate_statistics()
    # Исправлено: используем min_value и max_value
    assert 0 <= result.min_value <= 1000
    assert 0 <= result.max_value <= 1000


def test_to_dict():
    """Проверка сериализации результатов (сохранения в JSON)."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    result = analyzer.calculate_statistics()
    
    # В нашем коде используется dataclasses.asdict или __dict__
    result_dict = result.__dict__
    
    assert isinstance(result_dict, dict)
    # Исправлено: используем min_value и max_value
    assert "min_value" in result_dict
    assert "max_value" in result_dict
    assert "mean" in result_dict


def test_outlier_percentage():
    """Проверка, что количество выбросов не превышает разумный процент."""
    analyzer = OptimizedDataAnalyzer(data_size=1000)
    result = analyzer.calculate_statistics()
    
    # Мы поменяли правило на 3 сигмы, поэтому выбросов стало меньше.
    # Проверяем, что их не больше 5% (для нормального распределения должно быть ~0.3%)
    outlier_percentage = len(result.outliers) / len(analyzer.data)
    assert outlier_percentage < 0.05


def test_correlation_range():
    """Проверка, что коэффициенты корреляции находятся в пределах от -1 до 1."""
    analyzer = OptimizedDataAnalyzer(data_size=1000)
    correlations = analyzer.find_correlations(sample_size=10)
    
    for _, corr in correlations:
        assert -1.0 <= corr <= 1.0