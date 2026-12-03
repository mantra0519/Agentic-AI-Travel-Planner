# MCP server

The planner's tools are also published as a Model Context Protocol server built with the
official Python SDK (`mcp.server.fastmcp`). The same server is what the planning graph talks to
when `TOOLS_TRANSPORT=mcp`, through `langchain-mcp-adapters`.

| Tool | Wraps | Notes |
|---|---|---|
| `guides_search(place, topic, focus)` | `rag.guides.GuideSearch` | Wikivoyage index, empty string if the destination is not indexed |
| `web_search(query)` | `tools.places.PlaceSearch` | Tavily, needs `TAVILY_API_KEY` |
| `weather_forecast(city)` | `tools.weather` | OpenWeatherMap, JSON list of daily forecasts |
| `currency_rates(base, quotes)` | `tools.currency.fetch_rates` | Frankfurter (ECB), JSON rate table |

## One server or one per domain

One server with tool names prefixed by domain (`guides_`, `web_`, `weather_`, `currency_`).
The four domains share one process, one deployment and one set of environment variables, and
the Wikivoyage index (about 15 MB in memory) is loaded once instead of per server. A server per
domain would be the right split if different teams owned the tools or if one tool needed a
different runtime or scaling profile; the prefixes keep that split a mechanical change.

## Running it

```bash
uv run python -m travel_planner.mcp_servers.server
```

The server speaks MCP over stdio. To have the planning graph use it instead of in-process
tools, set `TOOLS_TRANSPORT=mcp`; the graph starts the server as a subprocess.

## Connecting Claude Desktop

Add the server to `claude_desktop_config.json` (Settings, Developer, Edit Config). Use absolute
paths; on Windows, escape backslashes.

```json
{
  "mcpServers": {
    "travel-planner": {
      "command": "uv",
      "args": [
        "--directory", "/absolute/path/to/Agentic-AI-Travel-Planner",
        "run", "python", "-m", "travel_planner.mcp_servers.server"
      ],
      "env": {
        "OPENWEATHERMAP_API_KEY": "your key",
        "TAVILY_API_KEY": "your key"
      }
    }
  }
}
```

Restart Claude Desktop; the four tools appear under the tools menu. The server reads the
Wikivoyage index from `data/rag/` relative to the project directory, which is why `--directory`
is set.

## Tests

`tests/test_mcp.py` lists the tools over an in-memory session, calls each one through the
LangChain adapter with HTTP mocked, checks the JSON parsing into domain types, and starts the
real stdio server to check it exposes the four namespaced tools.
