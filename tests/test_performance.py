import time
from optimized_data_analyzer import OptimizedDataAnalyzer


def test_numpy_faster_than_python():
    """Тест производительности: NumPy должен быть быстрее чистого Python."""
    # Берем массив из 100 000 элементов для наглядности
    analyzer = OptimizedDataAnalyzer(data_size=100000)
    
    # Замеряем время работы с NumPy
    start_numpy = time.time()
    analyzer.calculate_statistics(use_numpy=True)
    time_numpy = time.time() - start_numpy
    
    # Замеряем время работы со стандартной библиотекой Python
    start_python = time.time()
    analyzer.calculate_statistics(use_numpy=False)
    time_python = time.time() - start_python
    
    print(f"\nВремя NumPy: {time_numpy:.4f} сек.")
    print(f"Время Python: {time_python:.4f} сек.")
    
    # Проверяем, что NumPy быстрее (обычно он быстрее в 10-50 раз)
    assert time_numpy < time_python, "NumPy должен работать быстрее стандартной библиотеки!"


def test_correlation_performance():
    """Тест производительности поиска корреляций."""
    analyzer = OptimizedDataAnalyzer(data_size=10000)
    
    start_time = time.time()
    analyzer.find_correlations(sample_size=500)
    elapsed_time = time.time() - start_time
    
    # Проверяем, что поиск 500 выборок занимает меньше 2 секунд
    assert elapsed_time < 2.0, f"Поиск корреляций занял слишком много времени: {elapsed_time} сек."