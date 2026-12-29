# Makefile for TensorPlay Sphinx documentation and docs quality gates.

# You can set these variables from the command line.
SPHINXOPTS    ?= -j auto -WT --keep-going
SPHINXBUILD   ?= sphinx-build
SPHINXPROJ    ?= TensorPlay
SOURCEDIR     ?= source
BUILDDIR      ?= build
PYCMD         ?= python3

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile clean linkcheck doctest-snippets hygiene nitpick

# Strict cross-reference HTML build (enables Sphinx nitpicky mode).
nitpick:
	@SPHINX_NITPICKY=1 $(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Verify internal & first-party external links, reusing doctrees when available.
linkcheck:
	@$(SPHINXBUILD) -b linkcheck -d "$(BUILDDIR)/doctrees" "$(SOURCEDIR)" "$(BUILDDIR)/linkcheck" $(O) || true
	@$(PYCMD) tools/check_linkcheck_report.py "$(BUILDDIR)/linkcheck/output.json"

# Run CPU-safe documentation code snippet tests.
doctest-snippets:
	@$(PYCMD) tools/run_doctests.py

# Run strict documentation hygiene checks (autosummary, toctree, __all__, linkcode).
hygiene:
	@$(PYCMD) tools/check_docs_hygiene.py

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

clean:
	@echo "Removing everything under 'build' and 'source/generated'.."
	@rm -rf $(BUILDDIR)/html/ $(BUILDDIR)/doctrees $(BUILDDIR)/linkcheck $(BUILDDIR)/doctest $(SOURCEDIR)/generated
