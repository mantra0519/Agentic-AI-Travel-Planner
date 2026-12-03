.PHONY: lint test eval eval-replay guard-data guard-train guard-export guard-eval

lint:
	uv run ruff check
	uv run ruff format --check

test:
	uv run pytest -q

eval:
	uv run python -m travel_planner.evals.run --mode live --missing

eval-replay:
	uv run python -m travel_planner.evals.run --mode replay

guard-data:
	uv run --group ml python -m travel_planner.guard.data

guard-train:
	uv run --group ml python -m travel_planner.guard.train

guard-export:
	uv run --group ml python -m travel_planner.guard.export

guard-eval:
	uv run --group ml python -m travel_planner.guard.evaluate
