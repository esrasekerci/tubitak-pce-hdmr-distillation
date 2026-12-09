PYTHON ?= .venv/bin/python

.PHONY: all test run ablation figures report clean

all: test run ablation figures report

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) src/experiments.py

ablation:
	$(PYTHON) src/apc_ablation.py

figures:
	$(PYTHON) src/make_figures.py

report:
	cd report && latexmk -pdf -interaction=nonstopmode main.tex
	cp report/main.pdf Sekerci_Esra.pdf

clean:
	cd report && latexmk -C
