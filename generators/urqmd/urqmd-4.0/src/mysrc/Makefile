SHELL := /bin/bash

FC ?= gfortran
FFLAGS ?= -O3 -mcmodel=medium
URQMD_DIR := ../..
URQMD_OBJDIR := $(URQMD_DIR)/obj_$(shell uname -m)
WRAPPER_SOURCES := cmain.f cinit.f curqmd_input.f curqmd_evt.f curqmd_out.f
WRAPPER_OBJECTS := $(WRAPPER_SOURCES:.f=.o)

.PHONY: all clean

all: libcurqmd.a

libcurqmd.a: $(WRAPPER_OBJECTS)
	@test -f $(URQMD_OBJDIR)/dir || { \
		echo 'Missing upstream UrQMD objects; run make in the project root first'; \
		exit 1; \
	}
	@objects=$$(find $(URQMD_OBJDIR) -maxdepth 1 -name '*.o' ! -name 'urqmd.o' -print); \
	ar rcs $@ $$objects $(WRAPPER_OBJECTS)

%.o: %.f
	$(FC) $(FFLAGS) -c $< -o $@ -I$(URQMD_DIR)

clean:
	rm -f libcurqmd.a $(WRAPPER_OBJECTS)
