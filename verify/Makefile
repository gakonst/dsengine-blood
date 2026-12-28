# Needs only make and g++ (C++17). The GPU is reached through libcuda at run time.
#   make check                 everything that runs without a GPU: oracle self-test, harness, fault detection
#   make blood                 the Blood implementation of the same math (needs the blood toolchain)
#   make verify PLUGINS="..."  the harness on compiled plugins (default: the GPU builds, or the emulator builds without a GPU)
CXX ?= g++
CXXFLAGS ?= -O3 -march=native
FLAGS = -std=c++17 $(CXXFLAGS) -fopenmp-simd -Wall -Wextra -Werror -pthread
HEADERS = formats.h oracle.h memory.h harness.h ../abi/ds_kernel_plugin.h ../abi/ds_batch_plan.h ../kernels/include/ds_kernel_io.h \
          ../kernels_opt/include/kx_io.h
BASE = $(patsubst %,build/libunfused_%.so,csa moe decode mhc router dense)
GPU_PLUGINS = $(wildcard ../kernels/build/libds_*.so ../kernels_opt/build/lib*.so)
PLUGINS ?= $(if $(wildcard /dev/nvidiactl),$(GPU_PLUGINS),$(wildcard ../kernels/build/cpu/libds_*.so))

.PHONY: all check verify faults selftest vectors blood clean
all: build/verify_kernels build/selftest $(BASE)
build:
	mkdir -p build
build/%.o: %.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -c $< -o $@
build/verify_kernels: build/verify_kernels.o build/cases_moe.o build/cases_attention.o build/cases_layer.o
	$(CXX) $^ -o $@ -ldl -pthread
build/selftest: selftest.cpp formats.h oracle.h | build
	$(CXX) $(FLAGS) $< -o $@
build/libunfused_csa.so: KIND = 1
build/libunfused_moe.so: KIND = 2
build/libunfused_decode.so: KIND = 3
build/libunfused_mhc.so: KIND = 16
build/libunfused_router.so: KIND = 17
build/libunfused_dense.so: KIND = 18
$(BASE): unfused_plugin.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -fPIC -shared -fvisibility=hidden -DKIND=$(KIND) $< -o $@

selftest: build/selftest
	./build/selftest
# The Blood implementation against vectors from the C++ oracle.
vectors: build/selftest
	./build/selftest --blood-vectors > blood/vectors.blood
blood: vectors
	cd blood && blood test
faults: all
	./check_faults.sh
check: selftest faults
	./build/verify_kernels --quiet $(BASE)
verify: build/verify_kernels
	./build/verify_kernels $(ARGS) $(PLUGINS)
clean:
	rm -rf build
