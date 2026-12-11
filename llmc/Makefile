# fp32 GPT training (gpt.cu) and its test against gpt.py
NVCC ?= nvcc
NVCC_FLAGS = -O3 --use_fast_math -arch=native -std=c++17
NVCC_LDLIBS = -lcublas

all: gpt test_gpt

gpt: gpt.cu
	$(NVCC) $(NVCC_FLAGS) $< $(NVCC_LDLIBS) -o $@

test_gpt: test_gpt.cu gpt.cu
	$(NVCC) $(NVCC_FLAGS) $< $(NVCC_LDLIBS) -o $@

clean:
	rm -f gpt test_gpt

.PHONY: all clean
