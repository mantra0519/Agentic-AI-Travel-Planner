class Calculator:
    @staticmethod
    def multiply(a: float, b: float) -> float:
        return a * b

    @staticmethod
    def calculate_total(*values: float) -> float:
        return sum(values)

    @staticmethod
    def calculate_daily_budget(total: float, days: int) -> float:
        return total / days if days > 0 else 0
