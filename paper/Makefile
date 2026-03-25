.PHONY: all clean tectonic

PAPER = paper

all: $(PAPER).pdf

# Default: use tectonic (single-pass, handles bibtex automatically)
$(PAPER).pdf: $(PAPER).tex preamble.tex references.bib $(wildcard sections/*.tex)
	tectonic $(PAPER).tex

# Fallback: traditional pdflatex pipeline
pdflatex: $(PAPER).tex preamble.tex references.bib $(wildcard sections/*.tex)
	pdflatex $(PAPER)
	bibtex $(PAPER)
	pdflatex $(PAPER)
	pdflatex $(PAPER)

clean:
	rm -f $(PAPER).aux $(PAPER).bbl $(PAPER).blg $(PAPER).log $(PAPER).out $(PAPER).toc $(PAPER).pdf
