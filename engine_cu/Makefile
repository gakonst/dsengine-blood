CUDA ?= /usr/local/cuda-13.0
NVCC := $(CUDA)/bin/nvcc
ARCH ?= -gencode=arch=compute_103a,code=sm_103a
FLAGS := -O3 -std=c++20 $(ARCH) -Xcompiler -fPIC,-fvisibility=hidden,-Wall -I.
OBJS := $(patsubst %,build/%.o,weights ops_dense ops_attn ops_moe ops_engram decode forward)

all: libds_engine.so ds_probe

build/%.o: %.cu common.h select.h engine.h decode.h ds_engine.h tables/engram_consts.h
	@mkdir -p build
	$(NVCC) $(FLAGS) -c $< -o $@

libds_engine.so: $(OBJS)
	$(NVCC) -shared $(OBJS) -o $@ -ldl

ds_probe: cli_probe.cpp ds_engine.h
	g++ -O2 -std=c++17 -Wall $< -o $@ -ldl

clean:
	rm -rf build libds_engine.so ds_probe

.PHONY: all clean
