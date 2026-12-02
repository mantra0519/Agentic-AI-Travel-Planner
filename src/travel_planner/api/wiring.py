from travel_planner.agents.checkpoint import make_checkpointer
from travel_planner.agents.graph import GraphDeps, build_graph
from travel_planner.agents.tools import make_logistics_tools, make_research_tools
from travel_planner.api.plans import PlanService
from travel_planner.core.cache import ttl_cache
from travel_planner.core.llm import ModelLoader
from travel_planner.core.settings import Settings
from travel_planner.tools.currency import fetch_rates
from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import WeatherForecastTool


def build_plan_service(settings: Settings) -> PlanService:
    search = PlaceSearch(settings.gplaces_api_key)
    search.search = ttl_cache(ttl=settings.cache_ttl_seconds)(search.search)
    weather = WeatherForecastTool(settings.openweathermap_api_key)
    forecast = ttl_cache(ttl=settings.cache_ttl_seconds)(weather.get_daily_forecast)
    deps = GraphDeps(
        client=ModelLoader(settings.model_provider).load_client(settings),
        research_tools=make_research_tools(search),
        logistics_tools=make_logistics_tools(search, forecast),
        fetch_rates=fetch_rates,
        settings=settings,
    )
    return PlanService(build_graph(deps, make_checkpointer(settings.checkpoint_url)))
