PY ?= python

.PHONY: all check figures test clean
all: check figures

check:
	$(PY) reproduce/check_source_data.py

# rebuilds every figure and derived table and compares them with figures/published/
figures:
	rm -rf figures/output
	$(PY) reproduce/make_figures.py --out figures/output

# unit tests of the mechanism analysis (needs analysis/requirements.txt)
test:
	$(PY) analysis/mechanism/tests/test_mechanism.py

clean:
	rm -rf figures/output
