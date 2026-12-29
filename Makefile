NVCC ?= /usr/local/cuda/bin/nvcc
CXX ?= c++
PYTHON ?= python3
NVFLAGS ?= -O3 -std=c++17 -arch=sm_121a -Xcompiler "-O3 -fopenmp -march=native"

.PHONY: all engine packer check
all: engine packer
engine: build/nc422
packer: packing/watch.so

build/nc422: engine_v4/nc422_r04_v4.cu engine_v4/kernels_v4.cu engine_v4/kernels_v4.cuh engine_v4/codec.hpp engine_v4/rdma_link.hpp
	mkdir -p build
	$(NVCC) $(NVFLAGS) $(filter %.cu,$^) -o $@ -lcublas -lcrypto -libverbs -lzstd -lpthread

packing/watch.so: packing/header.cpp
	$(CXX) -O3 -std=c++17 -fPIC -shared -fopenmp $< -o $@

check: packer
	mkdir -p build
	$(CXX) -std=c++17 -O2 -fopenmp tests/codec.cpp -o build/codec_test -lcrypto
	./build/codec_test
	$(PYTHON) -B -m unittest discover -s tests -v
	$(PYTHON) -B tools/summarize.py
	$(PYTHON) -B tools/expert_report.py
	$(PYTHON) -B tools/r05_report.py

R05FLAGS ?= -O3 -std=c++17 -arch=sm_121a --use_fast_math -Xcompiler -fopenmp
R05LIBS = -lcublas -libverbs -lcrypto -lpthread -lzstd
R05HEADERS = engine_v4/codec.hpp engine_v4/rdma_link.hpp engine_v5/full_sampler.hpp engine_v5/kernels_v4.cuh engine_v5/cp2_kernels.cuh

.PHONY: r05 r05-probes check-sampler
r05: build/nc422_r05_v53 build/nc422_r05_v54
r05-probes: build/test_eq_overflow build/cp2_rdma_and_dsa_ab

build/nc422_r05_v%: engine_v5/nc422_r05_v%.cu engine_v5/kernels_v4.cu $(R05HEADERS)
	mkdir -p build
	$(NVCC) $(R05FLAGS) $(filter %.cu,$^) -o $@ $(R05LIBS)

build/test_eq_overflow: bench/test_eq_overflow.cu $(R05HEADERS)
	mkdir -p build
	$(NVCC) $(R05FLAGS) -Iengine_v5 $< -o $@

build/cp2_rdma_and_dsa_ab: bench/cp2_rdma_and_dsa_ab.cu engine_v5/kernels_v4.cu $(R05HEADERS)
	mkdir -p build
	$(NVCC) $(R05FLAGS) -Iengine_v5 -Iengine_v4 $(filter %.cu,$^) -o $@ $(R05LIBS)

check-sampler: bench/test_full_sampler_cli.cpp engine_v5/full_sampler.hpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -fopenmp $< -o build/test_full_sampler_cli
	$(PYTHON) -B bench/test_full_sampler.py
