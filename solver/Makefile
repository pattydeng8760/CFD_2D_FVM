# MPI finite-volume solver. Override MPI_DIR and RARRAY_DIR for cluster builds.
MPI_DIR ?= ../.mpi
RARRAY_DIR ?= $(HOME)/.local/rarray/include
CXX = mpicxx
# The MPICH wheel wrapper splits absolute paths containing spaces.
ifneq ($(wildcard $(MPI_DIR)/include/mpi.h),)
CXX = clang++
CPPFLAGS += -I$(MPI_DIR)/include
LDLIBS += -L$(MPI_DIR)/lib -Wl,-rpath,"$(shell cd $(MPI_DIR) && pwd)/lib" -lmpi -lpmpi
endif
CPPFLAGS += -I$(RARRAY_DIR) -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1
CXXFLAGS ?= -O3 -std=c++17
ifeq ($(shell uname),Darwin)
CPPFLAGS += -isysroot $(shell xcrun --show-sdk-path)
endif
OBJECTS = main.o blocks.o multigrid.o poisson.o finite_volume.o time_stepping.o
.PHONY: all clean
all: cfd_mpi

cfd_mpi: $(OBJECTS)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

%.o: %.cpp Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(OBJECTS:.o=.d)
clean:
	rm -f $(OBJECTS) $(OBJECTS:.o=.d) cfd_mpi
