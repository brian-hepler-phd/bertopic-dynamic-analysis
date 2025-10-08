# ====================================================================
# Makefile for the "Modular versus Hierarchical" Analysis Pipeline
# Author: Brian Hepler
# ====================================================================
# This file automates the entire research workflow. It uses stamp files
# for robust, incremental builds, only re-running steps whose
# dependencies have changed.

# --- Usage ---
# make all         : Run the core data processing and analysis pipeline.
# make figures     : Generate the final manuscript figures.
# make validation  : Run all validation and sensitivity analyses.
# make clean       : Remove all generated files and stamp files.

# --- Configuration ---
PYTHON = python3
CONFIG_FILE = config.yaml
STATIC_INPUT = data/clean/ml-arxiv-snapshot.csv

# Define stamp files that represent the completion of each major step.
STAMP_PREPARE_DATA   = .stamp_2_data_prepared
STAMP_DISAMBIGUATE   = .stamp_3_authors_disambiguated

# --- High-Level Targets ---
.PHONY: all clean

all: $(STAMP_DISAMBIGUATE)
	@echo "✅ Core pipeline is up-to-date."

# --- Core Pipeline Step Definitions ---

# Step 1: Preparing Author-Topic Data
$(STAMP_PREPARE_DATA): $(STAMP_TOPICS) prepare_author_data.py $(CONFIG_FILE)
	@echo "\n--- Running Step 2: Preparing Author-Topic Network Data ---"
	$(PYTHON) prepare_author_data.py
	@touch $@

# Step 2: Author Name Disambiguation
$(STAMP_DISAMBIGUATE): $(STAMP_PREPARE_DATA) disambiguate_authors.py $(CONFIG_FILE)
	@echo "\n--- Running Step 3: Author Name Disambiguation ---"
	$(PYTHON) disambiguate_authors.py
	@touch $@

# --- Housekeeping ---
.PHONY: clean

clean:
	@echo "🔥 Cleaning up generated files and stamp files..."
	rm -rf results/*
	rm -f data/clean/author_topic_networks.csv
	rm -f data/clean/author_topic_networks_disambiguated.csv
	rm -f .stamp_*
	@echo "🧹 Workspace is clean."