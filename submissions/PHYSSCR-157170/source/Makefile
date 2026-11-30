.PHONY: all clean

all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main_burau_1.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error response_to_referees.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error editorial_letter.tex

clean:
	latexmk -c main_burau_1.tex response_to_referees.tex editorial_letter.tex
