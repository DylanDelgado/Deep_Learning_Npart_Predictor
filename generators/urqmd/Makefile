SHELL := /bin/bash

NAME ?= urqmd
NUM ?= 1
JOBS ?= 1
EVENT_SEED ?= 12345

CXX ?= g++
FC ?= gfortran

URQMD_DIR := urqmd-4.0
URQMD_SRC := $(URQMD_DIR)/src
URQMD_OBJDIR := $(URQMD_DIR)/obj_$(shell uname -m)
CUSTOM_DIR := $(URQMD_SRC)/mysrc
BUILD_DIR := _build
TARGET := $(abspath $(BUILD_DIR)/$(NAME))
DATA_DIR := $(abspath ../../data/raw/urqmd)
RUN_DIR := $(DATA_DIR)/run
RUNS_DIR := $(DATA_DIR)/runs
TABLES := $(abspath tables.dat)
CUSTOM_LIB := $(CUSTOM_DIR)/libcurqmd.a
CUSTOM_SOURCES := $(CUSTOM_DIR)/cmain.f \
	$(CUSTOM_DIR)/cinit.f \
	$(CUSTOM_DIR)/curqmd_input.f \
	$(CUSTOM_DIR)/curqmd_evt.f \
	$(CUSTOM_DIR)/curqmd_out.f

ROOT_CFLAGS := $(shell root-config --cflags)
ROOT_LIBS := $(shell root-config --libs)

.PHONY: all clean local-run local-parallel collect help

all: $(TARGET)

URQMD_BINARY := $(URQMD_DIR)/urqmd.$(shell uname -m)

$(URQMD_BINARY):
	$(MAKE) -C $(URQMD_DIR) FC=$(FC) LD=$(FC)

$(CUSTOM_LIB): $(CUSTOM_SOURCES) $(URQMD_BINARY)
	$(MAKE) -C $(CUSTOM_DIR) FC=$(FC)

$(BUILD_DIR)/urqmd.o: urqmd.cc $(URQMD_SRC)/TUrQMD.h | $(BUILD_DIR)
	$(CXX) -O3 -c $(ROOT_CFLAGS) $< -o $@

$(TARGET): $(BUILD_DIR)/urqmd.o $(CUSTOM_LIB)
	$(CXX) -O3 -no-pie -o $@ $< \
		-L$(CUSTOM_DIR) -Wl,-Bstatic -lcurqmd -Wl,-Bdynamic \
		$(ROOT_LIBS) -lgfortran

$(BUILD_DIR):
	mkdir -p $@

local-run: $(TARGET)
	mkdir -p "$(DATA_DIR)"
	mkdir "$(RUN_DIR)"
	printf '%s\n' '$(EVENT_SEED)' > "$(RUN_DIR)/rdlist"
	ln -s "$(TARGET)" "$(RUN_DIR)/$(NAME)"
	ln -s "$(TABLES)" "$(RUN_DIR)/tables.dat"
	cd "$(RUN_DIR)" && ./$(NAME) > run.log 2>&1

local-parallel: $(TARGET)
	mkdir -p "$(DATA_DIR)"
	mkdir "$(RUNS_DIR)"
	@set -e; for i in $$(seq 1 $(NUM)); do \
		run_dir=$$(printf '$(RUNS_DIR)/urqmd_%04d' $$i); \
		mkdir "$$run_dir"; \
		printf '%s\n' $$(( $(EVENT_SEED) + $$i - 1 )) > "$$run_dir/rdlist"; \
		ln -s "$(TARGET)" "$$run_dir/$(NAME)"; \
		ln -s "$(TABLES)" "$$run_dir/tables.dat"; \
	done
	find "$(RUNS_DIR)" -mindepth 1 -maxdepth 1 -type d -print0 | \
		xargs -0 -P $(JOBS) -I {} bash -c 'cd "$$1" && ./$(NAME) > run.log 2>&1' _ {}

collect:
	bash pull_data.sh

clean:
	rm -rf $(BUILD_DIR)
	$(MAKE) -C $(CUSTOM_DIR) clean

help:
	@echo 'make                         Build the C++/Fortran wrapper'
	@echo 'make local-run               Run once in data/raw/urqmd/run'
	@echo 'make local-parallel NUM=16 JOBS=8'
	@echo 'make collect                 Copy ROOT files into data/raw/urqmd/roots'
	@echo 'make clean                   Remove build files; keep simulation data'
