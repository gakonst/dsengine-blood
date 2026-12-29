CUDA ?= $(shell if [ -x /usr/local/cuda-13.0/bin/nvcc ]; then echo /usr/local/cuda-13.0; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda; else dirname $$(dirname $$(which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)); fi)
NVCC := $(CUDA)/bin/nvcc
GPU_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
SM_ARCH := $(if $(GPU_CC),$(GPU_CC)a,103a)
ARCH ?= -gencode=arch=compute_$(SM_ARCH),code=sm_$(SM_ARCH)
FLAGS := -O3 -std=c++20 $(ARCH) -Xcompiler -fPIC,-fvisibility=hidden,-Wall -I.
# Set CUBLAS to a CUDA prefix containing include/cublasLt.h and lib[64].
CUBLAS ?= $(CUDA)
ifneq ($(wildcard $(CUBLAS)/include/cublasLt.h),)
FLAGS += -DDS_PREFILL_LT -I$(CUBLAS)/include
LT_LIB = -L$(CUBLAS)/lib64 -L$(CUBLAS)/lib -l:libcublasLt.so.13
endif
OBJS := $(patsubst %,build/%.o,weights ops_dense ops_attn ops_moe ops_engram decode truncate forward)

all: libds_engine.so ds_probe

build/ops_moe.o: FLAGS += -I../abi -I../kernels/include -I../kernels/src -I../kernels_opt/include -DDS_ARCH=$(GPU_CC)
build/ops_moe.o: prefill_moe.cuh ../kernels_opt/include/route_plan.cuh ../kernels_opt/include/kx.cuh ../kernels/src/sm100_tc.cuh

build/%.o: %.cu common.h select.h engine.h decode.h ds_engine.h tables/engram_consts.h
	@mkdir -p build
	$(NVCC) $(FLAGS) -c $< -o $@

libds_engine.so: $(OBJS)
	$(NVCC) -shared $(OBJS) -o $@ -ldl $(LT_LIB)

ds_probe: cli_probe.cpp ds_engine.h
	g++ -O2 -std=c++17 -Wall $< -o $@ -ldl

clean:
	rm -rf build libds_engine.so ds_probe

.PHONY: all clean
