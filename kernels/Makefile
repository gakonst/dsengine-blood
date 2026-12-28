# Thin wrapper over ninja. SM_ARCH=100a selects B200; NVCC=... picks the compiler.
.PHONY: all gpu cpu cpu-test clean csa_prefill mxfp4_moe decode_kv_swa
all: build.ninja
	ninja
gpu cpu csa_prefill mxfp4_moe decode_kv_swa: build.ninja
	ninja $@
cpu-test: build.ninja
	ninja cpu_test
build.ninja: gen_ninja.py
	python3 gen_ninja.py
clean:
	rm -rf build build.ninja .ninja_log .ninja_deps
