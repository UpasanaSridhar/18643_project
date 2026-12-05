CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas
LD_PARAMS ?=
OPENCL_ROOT ?= /usr
.PHONY: all test  sweep quickld-generated quickld-generated-gpu clean FORCE
all: test_hls

test_hls: src/ld.cpp src/test_hls.cpp include/ld.hpp hls/ld_top.cpp hls/ld_microkernel.hpp hls/ld_microkernel_outer.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -Iinclude src/ld.cpp src/test_hls.cpp hls/ld_top.cpp -o $@

test_fpga: src/ld.cpp src/test_fpga.cpp include/ld.hpp include/vcf_loader.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -Iinclude -I$(OPENCL_ROOT)/include src/ld.cpp src/test_fpga.cpp -L$(OPENCL_ROOT)/lib -lOpenCL -lz -o $@

test_fpga_inline: src/test_fpga_inline.cpp src/ld.cpp include/ld.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -Iinclude -I$(OPENCL_ROOT)/include src/test_fpga_inline.cpp src/ld.cpp -L$(OPENCL_ROOT)/lib -lOpenCL -o $@

# FPGA run on quickLD's COVID-19 test dataset (see src/test_fpga_covid.cpp).
# The default LD_MAX_K / LD_MAX_LOCI in hls/ld_config.hpp already fit the dataset.
test_fpga_covid: src/ld.cpp src/test_fpga_covid.cpp include/ld.hpp include/vcf_loader.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -Iinclude -I$(OPENCL_ROOT)/include src/ld.cpp src/test_fpga_covid.cpp -L$(OPENCL_ROOT)/lib -lOpenCL -lz -o $@

# Same test with the HLS kernel compiled natively (C simulation, no board).
test_fpga_covid_native: src/ld.cpp src/test_fpga_covid.cpp include/ld.hpp include/vcf_loader.hpp hls/ld_top.cpp hls/ld_microkernel.hpp hls/ld_microkernel_outer.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -DLD_NATIVE_KERNEL -Iinclude src/ld.cpp src/test_fpga_covid.cpp hls/ld_top.cpp -lz -o $@

generate_hls_vcf: src/ld.cpp src/generate_hls_vcf.cpp include/ld.hpp hls/ld_config.hpp FORCE
	$(CXX) $(CXXFLAGS) $(LD_PARAMS) -Iinclude src/ld.cpp src/generate_hls_vcf.cpp -o $@

FORCE:
test: test_hls
	./test_hls 10 10 17
	./test_hls 10 65 17
	./test_hls 11 128 23

quickld-generated:
	bash scripts/run_quickld_generated.sh

quickld-generated-gpu:
	bash scripts/run_quickld_generated.sh 10 10 17 quickld_generated_gpu gpu

sweep:
	@set -e; for shape in '2 2' '4 4' '3 5'; do \
	  set -- $$shape; \
	  for width in 8 16 64; do \
	    $(MAKE) --no-print-directory test_hls LD_PARAMS="-DLD_MR=$$1 -DLD_NR=$$2 -DLD_MAX_K=128 -DLD_POP_WIDTH=$$width"; \
	    ./test_hls 10 10 17; ./test_hls 10 65 17; ./test_hls 11 128 23; \
	  done; \
	done

clean:
	rm -f test_hls test_quickLD test_fpga test_fpga_inline test_fpga_covid test_fpga_covid_native generate_hls_vcf
