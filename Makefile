.PHONY: install test demo estimate run label report

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

demo:            ## offline: real questions, simulated systems with known quality
	python scripts/run_eval.py --simulate

estimate:        ## prints the live cost estimate, calls nothing
	python scripts/run_eval.py

run:             ## live run on the Claude API (needs ANTHROPIC_API_KEY)
	python scripts/run_eval.py --yes

label:           ## label judged answers yourself, blind to the judge
	python scripts/label.py

report:          ## recompute every statistic from saved runs, no API calls
	python scripts/run_eval.py --report-only
