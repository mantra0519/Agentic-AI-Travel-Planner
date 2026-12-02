from travel_planner.tools.calculator import Calculator


def test_multiply():
    assert Calculator.multiply(3, 4) == 12


def test_calculate_total():
    assert Calculator.calculate_total(10, 20, 30) == 60


def test_calculate_daily_budget():
    assert Calculator.calculate_daily_budget(300, 3) == 100


def test_calculate_daily_budget_zero_days():
    assert Calculator.calculate_daily_budget(300, 0) == 0
