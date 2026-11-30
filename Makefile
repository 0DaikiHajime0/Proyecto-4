.PHONY: install test lint validate prepare train evaluate monitor evidently traffic api stack

install:
	python -m pip install -r requirements.txt

lint:
	python -m ruff check src app tests monitoring

test:
	python -m pytest -q

validate:
	python -m fraud_detection.cli validate-data

prepare:
	python -m fraud_detection.cli prepare-data

train:
	python -m fraud_detection.cli train --automl

evaluate:
	python -m fraud_detection.cli evaluate

monitor:
	python -m fraud_detection.cli monitor --evidently

evidently:
	python monitoring/generate_evidently_reports.py

traffic:
	python monitoring/send_traffic.py

api:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

stack:
	docker compose up --build -d
