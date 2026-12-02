from langchain_core.tools import BaseTool, tool

from travel_planner.tools.currency import CurrencyConverter


class CurrencyConverterTool:
    def __init__(self) -> None:
        self.currency_service = CurrencyConverter()
        self.currency_converter_tool_list = self._setup_tools()

    def _setup_tools(self) -> list[BaseTool]:
        @tool
        def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
            """Convert amount from one currency to another"""
            return self.currency_service.convert(amount, from_currency, to_currency)

        return [convert_currency]
