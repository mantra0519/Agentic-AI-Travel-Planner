from travel_planner.agents.checkpoint import make_checkpointer
from travel_planner.agents.graph import GraphDeps, build_graph
from travel_planner.agents.mcp_tools import McpToolbox
from travel_planner.agents.nodes.budget import RateFetcher
from travel_planner.agents.tools import (
    ForecastFn,
    Guides,
    Web,
    make_logistics_tools,
    make_research_tools,
)
from travel_planner.api.plans import PlanService
from travel_planner.core.cache import ttl_cache
from travel_planner.core.llm import load_routed
from travel_planner.core.log import logger
from travel_planner.core.settings import Settings
from travel_planner.observability.tracing import TracingClient
from travel_planner.rag.guides import GuideSearch
from travel_planner.rag.retrieve import INDEX_DIR, Retriever
from travel_planner.tools.currency import fetch_rates
from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import WeatherForecastTool


def load_retriever(dense: bool = True) -> Retriever | None:
    try:
        return Retriever.load(INDEX_DIR, dense=dense)
    except FileNotFoundError:
        logger.warning(
            "Wikivoyage index not found in %s - guide search falls back to web search", INDEX_DIR
        )
        return None


def providers(settings: Settings) -> tuple[Guides, Web, ForecastFn, RateFetcher]:
    if settings.tools_transport == "mcp":
        box = McpToolbox.connect()
        return box, box, box.forecast, box.rates
    cached = ttl_cache(ttl=settings.cache_ttl_seconds)
    web = PlaceSearch()
    web.search = cached(web.search)
    forecast = cached(WeatherForecastTool(settings.openweathermap_api_key).get_daily_forecast)
    dense = settings.retrieval_method != "bm25"
    guides = GuideSearch(load_retriever(dense), method=settings.retrieval_method)
    return guides, web, forecast, fetch_rates


def build_plan_service(settings: Settings) -> PlanService:
    guides, web, forecast, rates = providers(settings)
    planner = load_routed(settings, settings.planner_models)
    light = load_routed(settings, settings.light_models)
    deps = GraphDeps(
        client=TracingClient(planner, settings.model_provider),
        light_client=TracingClient(light, settings.model_provider),
        research_tools=make_research_tools(guides, web),
        logistics_tools=make_logistics_tools(guides, web, forecast),
        fetch_rates=rates,
        settings=settings,
    )
    return PlanService(build_graph(deps, make_checkpointer(settings.checkpoint_url)))
