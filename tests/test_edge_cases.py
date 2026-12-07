import pytest
import numpy as np
import os
import json
from optimized_data_analyzer import OptimizedDataAnalyzer


def test_empty_data_correlations():
    """Проверка поиска корреляций на пустом массиве (0 элементов)."""
    analyzer = OptimizedDataAnalyzer(data_size=0)
    correlations = analyzer.find_correlations()
    assert correlations == []


def test_small_data_correlations():
    """Проверка поиска корреляций на очень маленьком массиве (меньше 20)."""
    analyzer = OptimizedDataAnalyzer(data_size=10)
    correlations = analyzer.find_correlations()
    assert correlations == []


def test_single_value_data():
    """Проверка статистики, когда в массиве только одно значение."""
    analyzer = OptimizedDataAnalyzer(data_size=1)
    # Теперь и Python, и NumPy версии безопасно обрабатывают 1 элемент
    result = analyzer.calculate_statistics(use_numpy=False)
    
    assert result.mean == result.min_value == result.max_value
    assert result.std == 0.0
    assert result.variance == 0.0


def test_outliers_extreme_cases():
    """Проверка, что массив без выбросов не дает ложных срабатываний."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    # Вручную перезаписываем данные на строго одинаковые (нет разброса -> нет выбросов)
    analyzer.data = np.full(100, 50.0) 
    
    result = analyzer.calculate_statistics()
    
    assert len(result.outliers) == 0
    assert result.std == 0.0


def test_save_results_empty(tmp_path):
    """Проверка сохранения результатов, если они еще не вычислены."""
    analyzer = OptimizedDataAnalyzer(data_size=100)
    
    # Используем tmp_path (встроенная фикстура pytest для временных файлов)
    filepath = tmp_path / "test_results.json"
    analyzer.save_results(str(filepath))
    
    # Проверяем, что файл создался
    assert os.path.exists(filepath)
    
    # Проверяем, что внутри валидный JSON и есть нужные ключи
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert "mean" in data
        assert "min_value" in data
        assert "outliers" in data


def test_invalid_file_path():
    """Проверка поведения при попытке сохранить файл в несуществующую папку."""
    analyzer = OptimizedDataAnalyzer(data_size=10)
    analyzer.calculate_statistics()
    
    # Пытаемся сохранить в папку, которой нет (должно вызвать FileNotFoundError)
    with pytest.raises(FileNotFoundError):
        analyzer.save_results("non_existent_folder/results.json")