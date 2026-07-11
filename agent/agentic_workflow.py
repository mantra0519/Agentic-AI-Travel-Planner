
from langchain_core.messages import AIMessage
from utils.model_loader import ModelLoader
from utils.settings import get_settings
from prompt_library.prompt import SYSTEM_PROMPT
from langgraph.graph import StateGraph, MessagesState, END, START
from langgraph.prebuilt import ToolNode, tools_condition
from tools.weather_info_tool import WeatherInfoTool
from tools.place_search_tool import PlaceSearchTool
from tools.expense_calculator_tool import CalculatorTool
from tools.currency_conversion_tool import CurrencyConverterTool

class GraphBuilder():
    def __init__(self,model_provider: str = "openai"):
        self.model_loader = ModelLoader(model_provider=model_provider)
        self.llm = self.model_loader.load_llm()
        
        self.tools = []
        
        self.weather_tools = WeatherInfoTool()
        self.place_search_tools = PlaceSearchTool()
        self.calculator_tools = CalculatorTool()
        self.currency_converter_tools = CurrencyConverterTool()
        
        self.tools.extend([* self.weather_tools.weather_tool_list, 
                           * self.place_search_tools.place_search_tool_list,
                           * self.calculator_tools.calculator_tool_list,
                           * self.currency_converter_tools.currency_converter_tool_list])
        
        self.llm_with_tools = self.llm.bind_tools(tools=self.tools)
        
        self.graph = None
        
        self.system_prompt = SYSTEM_PROMPT
    
    
    def agent_function(self,state: MessagesState):
        """Main agent function"""
        user_question = state["messages"]
        trimmed_history = self._trim_history(user_question)
        input_question = [self.system_prompt] + trimmed_history
        response = self.llm_with_tools.invoke(input_question)
        return {"messages": [response]}

    def _trim_history(self, messages: list) -> list:
        """Cap how much tool-call history gets resent to the LLM each turn.

        Every turn resends the full conversation, so a long tool-calling loop
        grows tokens fast. Groups messages into (AIMessage + its ToolMessage
        results) turns and keeps only the most recent N, always preserving the
        original question so the model never loses the actual ask. Grouping
        (rather than a raw message-count cutoff) avoids ever splitting a tool
        call from its result, which providers reject as an invalid sequence.
        """
        if not messages:
            return messages

        first_message, rest = messages[0], messages[1:]
        window = get_settings().agent_history_window

        turns: list[list] = []
        for msg in rest:
            if isinstance(msg, AIMessage):
                turns.append([msg])
            elif turns:
                turns[-1].append(msg)
            else:
                turns.append([msg])

        kept = turns[-window:] if len(turns) > window else turns
        return [first_message] + [msg for turn in kept for msg in turn]
    def build_graph(self):
        graph_builder=StateGraph(MessagesState)
        graph_builder.add_node("agent", self.agent_function)
        graph_builder.add_node("tools", ToolNode(tools=self.tools))
        graph_builder.add_edge(START,"agent")
        graph_builder.add_conditional_edges("agent",tools_condition)
        graph_builder.add_edge("tools","agent")
        graph_builder.add_edge("agent",END)
        self.graph = graph_builder.compile()
        return self.graph
        
    def __call__(self):
        return self.build_graph()