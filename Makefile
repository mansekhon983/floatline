PYTHON ?= python3
CXX ?= c++

.PHONY: help run predict test native bench synthetic scale120 nn5 portfolio
help:
	@echo 'Run make run, predict, test, bench, synthetic, scale120, nn5 or portfolio. See README.md.'

run:
	$(PYTHON) scripts/fetch.py
	$(PYTHON) -m floatline run data/tehran.csv --out build/tehran

predict:
	$(PYTHON) -m floatline predict data/tehran.csv --out build/tehran

test:
	OMP_NUM_THREADS=1 $(PYTHON) -m unittest discover -s tests -v

native: native/libseasonal.so

native/libseasonal.so: native/seasonal.cpp
	$(CXX) -std=c++17 -O3 -ffp-contract=off -fPIC -shared $< -o $@

bench: native
	$(PYTHON) scripts/bench_native.py

synthetic:
	$(PYTHON) -m floatline.etl benchmark --work-dir build/scale
	$(PYTHON) -m floatline run build/scale/daily.csv --out build/synthetic

scale120:
	$(PYTHON) -m floatline.etl benchmark --work-dir build/scale120 --atms 120
	$(PYTHON) -m floatline run build/scale120/daily.csv --out build/synthetic120

nn5:
	$(PYTHON) -m floatline.nn5 --out data/nn5.csv
	$(PYTHON) -m floatline run data/nn5.csv --out build/nn5
	$(PYTHON) scripts/masked_scores.py build/nn5 data/nn5_filled.csv

portfolio: run nn5 synthetic scale120
	$(PYTHON) -m floatline.portfolio --build build --out build/portfolio
	$(PYTHON) scripts/figure.py build/portfolio/index.html build/portfolio/figure.svg
