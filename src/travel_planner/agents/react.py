from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from travel_planner.agents.bindings.calculator import CalculatorTool
from travel_planner.agents.bindings.currency import CurrencyConverterTool
from travel_planner.agents.bindings.places import PlaceSearchTool
from travel_planner.agents.bindings.weather import WeatherInfoTool
from travel_planner.agents.prompts import SYSTEM_PROMPT
from travel_planner.core.llm import ModelLoader
from travel_planner.core.settings import get_settings


def build_tools() -> list[BaseTool]:
    return [
        *WeatherInfoTool().weather_tool_list,
        *PlaceSearchTool().place_search_tool_list,
        *CalculatorTool().calculator_tool_list,
        *CurrencyConverterTool().currency_converter_tool_list,
    ]


def group_into_turns(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    turns: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, AIMessage) or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


class GraphBuilder:
    def __init__(self, model_provider: str = "openai") -> None:
        self.llm = ModelLoader(model_provider=model_provider).load_llm()
        self.tools = build_tools()
        self.llm_with_tools = self.llm.bind_tools(tools=self.tools)
        self.system_prompt = SYSTEM_PROMPT

    def agent_function(self, state: MessagesState) -> dict[str, list[BaseMessage]]:
        history = self._trim_history(state["messages"])
        response = self.llm_with_tools.invoke([self.system_prompt, *history])
        return {"messages": [response]}

    def _trim_history(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if not messages:
            return messages
        question, rest = messages[0], messages[1:]
        window = get_settings().agent_history_window
        kept = group_into_turns(rest)[-window:]
        return [question, *(message for turn in kept for message in turn)]

    def build_graph(self) -> CompiledStateGraph:
        graph = StateGraph(MessagesState)
        graph.add_node("agent", self.agent_function)
        graph.add_node("tools", ToolNode(tools=self.tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        return graph.compile()

    def __call__(self) -> CompiledStateGraph:
        return self.build_graph()
