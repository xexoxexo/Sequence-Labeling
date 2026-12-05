.PHONY: install install-all lint format test cov smoke train serve docker-build clean

install:        ## instalasi inti + dev + serve (tanpa torch)
	pip install -c constraints-tested.txt -e ".[dev,serve]"

install-all:    ## + transformer (butuh torch)
	pip install -c constraints-tested.txt -e ".[dev,serve,transformer]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest

cov:
	pytest --cov=panji_event --cov-report=term-missing

smoke:          ## uji cepat pipeline penuh dengan data dummy (CRF saja, tanpa unduhan)
	panji-train --config configs/smoke.yaml --dummy --output-dir runs/smoke

train:          ## eksperimen penuh pada korpus asli (data/panji_event_annotations.jsonl)
	panji-train --config configs/default.yaml

serve:          ## API lokal; set PANJI_MODEL_DIR ke artefak model
	uvicorn panji_event.serving.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t panji-event:0.1.0 .

clean:
	rm -rf runs .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info
