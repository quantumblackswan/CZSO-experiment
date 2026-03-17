.PHONY: test run-sim run-hw figures clean

test:
	python -m pytest tests/ -v

run-sim:
	python run_experiment.py --mode simulator --n-configs 20 --shots 8192

run-quick:
	python run_experiment.py --mode simulator --n-configs 5 --shots 1024

run-hw:
	python run_experiment.py --mode hardware --backend ibm_torino

figures:
	python analyze_results.py data/czso_results_simulator_42.json

clean:
	rm -rf data/*.json figures/*.png figures/*.pdf __pycache__ czso/__pycache__ tests/__pycache__
