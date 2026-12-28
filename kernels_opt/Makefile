# Shortcuts over ninja. build.ninja is generated for this machine by gen_ninja.py.
.PHONY: all cpu_test check bench clean
all:
	python3 gen_ninja.py
	ninja
# Every kernel's source on the CPU emulator. No GPU, no nvcc.
cpu_test:
	python3 gen_ninja.py
	ninja cpu_test
# The same checks on the GPU. Run before any timing.
check: all
	./build/test_fused build
bench: all
	./build/bench_fused build
clean:
	rm -rf build
