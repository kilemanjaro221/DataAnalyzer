import pytest
import os
import json
from optimized_data_analyzer import OptimizedDataAnalyzer


def test_full_workflow(tmp_path):
    """Интеграционный тест: полный цикл работы (анализ -> корреляции -> сохранение)."""
    # 1. Инициализация
    analyzer = OptimizedDataAnalyzer(data_size=1000)
    
    # 2. Расчет статистики
    result = analyzer.calculate_statistics(use_numpy=True)
    assert result is not None
    assert result.mean > 0
    
    # 3. Поиск корреляций (проверяем, что метод не падает)
    correlations = analyzer.find_correlations(sample_size=10)
    assert isinstance(correlations, list)
    
    # 4. Сохранение в файл
    filepath = tmp_path / "integration_result.json"
    analyzer.save_results(str(filepath))
    
    # 5. Проверка файла
    assert os.path.exists(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["mean"] == result.mean
        assert "outliers" in data
        assert len(data["outliers"]) == len(result.outliers)