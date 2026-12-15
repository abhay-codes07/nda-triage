SPLIT ?= test
# first 94 test contracts: every LLM answer for these is cached in cache/llm (no API key needed).
# Use CONTRACTS=0 for the whole split (needs a Gemini key for the uncached contracts).
CONTRACTS ?= 94
PY ?= python

.PHONY: setup hydradb data ingest eval eval-dev ablations demo test

setup:
	$(PY) -m pip install -e .
	mkdir -p .hydradb/store
	test -f .hydradb/auth-token || printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token

hydradb:
	docker compose up -d
	until curl -fsS http://127.0.0.1:9090/readyz >/dev/null; do sleep 1; done

data:
	bash scripts/get_data.sh

ingest: hydradb data
	$(PY) scripts/ingest.py --split $(SPLIT)

# reruns every number in results/ (LLM answers are cached in cache/llm)
eval: ingest
	$(PY) scripts/run_eval.py --split $(SPLIT) --systems vector,graph,full $(if $(filter-out 0,$(CONTRACTS)),--contracts $(CONTRACTS))
	$(PY) scripts/analyze.py --split $(SPLIT)

ablations: ingest
	$(PY) scripts/run_eval.py --split $(SPLIT) --systems vector,graph,graph-no-parent,graph-no-excepts,graph-all-edges --retrieval-only

demo: hydradb
	streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q
