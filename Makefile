.PHONY: install test cpp-bench run-fast run-full colab clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e . -r requirements.txt

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v tests/

cpp-bench:
	c++ -O3 -std=c++17 cpp/bench_controller.cpp -o cpp/bench_controller
	./cpp/bench_controller

run-fast:
	PYTHONPATH=src $(PYTHON) experiments/run_all.py --mode fast --seed 42 --output-dir results/

run-full:
	PYTHONPATH=src $(PYTHON) experiments/run_all.py --mode full --seed 42 --output-dir results/

colab:
	bash scripts/run_colab.sh --gpu T4 --mode full --seed 42

clean:
	rm -rf results/ cpp/bench_controller build/ dist/ src/*.egg-info .pytest_cache
