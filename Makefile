.PHONY: install format lint check test ci test-gpu list fit benchmark report plots serve run compare query exec pull cost strip

install:
	uv sync --extra cpu
	uv run pre-commit install

format:
	uv run ruff format
	uv run ruff check --fix

lint:
	@uv run ruff format --check && uv run ruff check || \
		{ echo "Lint failed; run \`make format\` to fix."; exit 1; }
	@uv run lint-imports --no-cache --no-logo

check: lint
	uv run pyright

test:
	uv run pytest

ci: check test

# Uploads uncommitted edits (unlike snapshot-based Modal targets below).
test-gpu:
	uv run modal run modal_app.py::main $(if $(GPU),--gpu $(GPU)) --allow-dirty \
		--cmd "python -m pytest --run-gpu"

list:
	@uv run python -m experiments list

# Snapshot HEAD into a detached worktree per launch so local edits cannot leak into remote runs.
SNAPSHOT = for old in $(CURDIR)/.snapshots/*; do \
		case "$${old\#\#*/}" in *-*) kill -0 "$${old\#\#*-}" 2>/dev/null && continue;; esac; \
		test -e "$$old" && git worktree remove --force "$$old"; \
	done; git worktree prune; \
	commit=$$(git rev-parse HEAD); snapshot=$(CURDIR)/.snapshots/$$commit-$$$$; \
	git worktree add --quiet --detach $$snapshot $$commit && \
	trap "git -C $(CURDIR) worktree remove --force $$snapshot" EXIT && \
	cd $$snapshot && export PYTHONPATH=$$snapshot/src
MODAL = $(CURDIR)/.venv/bin/modal run
CHECK = $(CURDIR)/.venv/bin/python -m experiments $(PAIR) $(MAPPER) check --launch
NEEDS = test -n "$(PAIR)" -a -n "$(MAPPER)" || \
	{ echo "Set PAIR and MAPPER (none for natives)."; exit 1; }
DIRTY = git diff --quiet HEAD && test -z "$$(git ls-files --others --exclude-standard)" || \
	echo "HEAD is used as committed. Uncommitted changes are left out."

QUOTE_ESC = \"

fit:
	@$(NEEDS)
	@$(DIRTY)
	@$(SNAPSHOT) && app=$$($(CHECK) run fit $(ARGS)) && $(MODAL) --detach $$app::main --pair $(PAIR) \
		--cmd "python -m experiments $(PAIR) $(MAPPER) fit $(subst ",$(QUOTE_ESC),$(ARGS))"

# Fans out one GPU container per task in parallel (TASKS=a,b to limit).
benchmark:
	@$(NEEDS)
	@$(DIRTY)
	@$(SNAPSHOT) && app=$$($(CHECK) run benchmark $(if $(TASKS),--tasks $(TASKS)) $(ARGS)) && \
		$(MODAL) --detach $$app::main --pair $(PAIR) --tasks $(or $(TASKS),all) \
		--cmd "python -m experiments $(PAIR) $(MAPPER) benchmark $(subst ",$(QUOTE_ESC),$(ARGS))"

report:
	@$(NEEDS)
	@uv run python -m experiments $(PAIR) $(MAPPER) report $(ARGS)

plots:
	@uv run python -m experiments.plots $(ARGS)

# Attached (Ctrl-C stops the server). Pass DRAIN=1 to drain in-flight requests on shutdown.
SERVE = serve --cluster $(CLUSTER)$(if $(ROUTES), --routes $(ROUTES))$(if $(DRAIN), --drain)
serve:
	@$(NEEDS)
	@test -n "$(CLUSTER)" || { echo "Set CLUSTER, e.g. target-only-4-h200. \`make list\` shows them."; exit 1; }
	@$(DIRTY)
	@$(SNAPSHOT) && app=$$($(CHECK) serve $(SERVE)) && $(MODAL) $$app::serve --cluster $(CLUSTER) \
		--cmd "python -m experiments $(PAIR) $(MAPPER) $(SERVE)"

# General Modal launcher for single-GPU or cluster (bench-serve) runs.
RUN_ARGS = $(ARGS)$(if $(CLUSTER), --cluster $(CLUSTER))
run:
	@$(NEEDS)
	@test -n "$(ARGS)" || { echo "Set ARGS, e.g. ARGS=\"bench-serve --concurrency 64\"."; exit 1; }
	@$(DIRTY)
	@$(SNAPSHOT) && app=$$($(CHECK) $(if $(CLUSTER),cluster,run) $(RUN_ARGS)) && \
		$(MODAL) --detach $$app::main $(if $(CLUSTER),--cluster $(CLUSTER),--pair $(PAIR)) \
		--cmd "python -m experiments $(PAIR) $(MAPPER) $(subst ",$(QUOTE_ESC),$(RUN_ARGS))"

compare:
	@test -n "$(A)" -a -n "$(B)" || { echo "Set A and B to two parquet files."; exit 1; }
	@uv run python -m experiments compare $(A) $(B)

query:
	uv run python query_cli.py

exec:
	@test -n "$(CMD)" || { echo "Set CMD."; exit 1; }
	@$(DIRTY)
	@$(SNAPSHOT) && $(MODAL) --detach modal_app.py::main $(if $(PAIR),--pair $(PAIR)) \
		$(if $(GPU),--gpu $(GPU)) --cmd "$(subst ",$(QUOTE_ESC),$(CMD))"

RESULTS_VOLUME = kvrelay-experiment-results
# Explicit allowlist skips bulky feature shards and archived snapshots on the results volume.
PULL_DIRS = benchmarks bench-serve bench-serve-vllm fits

pull:
	@set -eu; trap 'rm -rf results.pulling' EXIT; \
	rm -rf results.pulling; \
	for raw in $(or $(ONLY),$(PULL_DIRS)); do \
		path=$${raw#/}; path=$${path%/}; \
		parent=$$(dirname "$$path"); \
		mkdir -p "results.pulling/$$parent"; \
		uv run modal volume get $(RESULTS_VOLUME) "$$path" "results.pulling/$$parent/"; \
		mkdir -p "results/$$parent"; \
		rm -rf "results/$$path"; \
		mv "results.pulling/$$path" "results/$$path"; \
	done

cost:
	@uv run python -m experiments.cost $(if $(DAYS),--days $(DAYS))


# Extensions add their own targets.
-include $(wildcard experiments/*/Makefile)
