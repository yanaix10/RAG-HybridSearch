.PHONY: up down reindex test eval serve download

download:
	.venv/bin/python scripts/download_handbook.py

reindex:
	.venv/bin/rag-cli reindex

serve:
	.venv/bin/rag-cli serve --port 8080

test:
	.venv/bin/pytest -q

eval:
	.venv/bin/python eval/run_eval.py

up:
	docker compose up -d --build

down:
	docker compose down
