PYTHON ?= python3
CXX ?= c++
-include .local.mk

.PHONY: help run predict test native bench synthetic scale120
help:
	@echo 'Run make run, predict, test, bench, synthetic or scale120. See README.md.'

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
