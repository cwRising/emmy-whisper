# Native front end: C WAV reader + C++ log-mel reference, as a shared library (for ctypes) and a CLI tool.
# The CUDA kernel builds separately through PyTorch: `pip install -e .` (see setup.py).
CC      ?= gcc
CXX     ?= g++
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -fPIC
CXXFLAGS?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -fPIC
BUILD   := build

all: $(BUILD)/libewfront.so $(BUILD)/ew_logmel

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/wav_reader.o: csrc/wav_reader.c csrc/wav_reader.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/logmel.o: csrc/logmel.cpp csrc/logmel.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/libewfront.so: $(BUILD)/wav_reader.o $(BUILD)/logmel.o
	$(CXX) -shared -o $@ $^

$(BUILD)/ew_logmel: csrc/ew_logmel_cli.cpp $(BUILD)/wav_reader.o $(BUILD)/logmel.o
	$(CXX) $(CXXFLAGS) -o $@ $^

test: all
	python -m pytest -q tests

clean:
	rm -rf $(BUILD)

.PHONY: all test clean emulate

# Run the CUDA kernel's code on the CPU against the C++ reference (no GPU needed; used by CI).
$(BUILD)/kernel_body.cpp: csrc/logmel_kernel.cu | $(BUILD)
	sed -E 's/<<<[^>]*>>>//' $< > $@

$(BUILD)/emulate: tests/cuda_emulation/emulate.cpp $(BUILD)/kernel_body.cpp csrc/logmel.cpp
	$(CXX) -std=c++17 -O2 -w -Itests/cuda_emulation -I$(BUILD) -Icsrc -o $@ tests/cuda_emulation/emulate.cpp csrc/logmel.cpp

emulate: $(BUILD)/emulate
	./$(BUILD)/emulate
