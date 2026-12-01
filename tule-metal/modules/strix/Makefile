ROCM := /home/artk/ai/amd-ml/.venv/lib/python3.14/site-packages/_rocm_sdk_core
LLVM_BIN := $(ROCM)/lib/llvm/bin
BC_DIR := $(ROCM)/lib/llvm/amdgcn/bitcode

CC := gcc
CFLAGS := -O3 -march=native -std=gnu11 -Wall -Wextra -Iinclude -I$(ROCM)/include
LDFLAGS := -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -l:libamdhip64.so.7 -lm -lpthread

HSACOS := build/gfx1151_asm.hsaco build/strix_kernels.hsaco build/strix_decode_fast.hsaco build/strix_prefill.hsaco build/strix_gqa_moe.hsaco
OBJS   := build/main.o build/glm_model.o build/glm_prefill.o build/universal_model.o build/gguf.o build/quant.o build/massive.o build/safetensors.o build/tokenizer.o build/host_avx512.o

all: $(HSACOS) build/test_kernels build/test_multiarch build/test_tokenizer build/strix-metal

build:
	mkdir -p build

build/gfx1151_asm.hsaco: kernels/gfx1151_asm.s | build
	$(LLVM_BIN)/clang -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1151 -c $< -o build/gfx1151_asm.o
	$(LLVM_BIN)/ld.lld -shared build/gfx1151_asm.o -o $@

build/%.hsaco: kernels/%.hip | build
	$(LLVM_BIN)/clang++ -x hip --cuda-device-only --offload-arch=gfx1151 -O3 \
		--rocm-path=$(ROCM) --rocm-device-lib-path=$(BC_DIR) -I$(ROCM)/include $< -o $@

build/host_avx512.o: src/host_avx512.S | build
	$(CC) -c $< -o $@

build/%.o: src/%.c include/*.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/test_kernels: tests/test_kernels.c build/quant.o build/host_avx512.o | build
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_multiarch: tests/test_multiarch.c build/quant.o build/massive.o build/safetensors.o build/host_avx512.o | build
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

build/test_tokenizer: tests/test_tokenizer.c build/gguf.o build/tokenizer.o | build
	$(CC) $(CFLAGS) $^ -lm -o $@

build/strix-metal: $(OBJS) | build
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test: all
	./build/test_kernels
	./build/test_multiarch
	./build/test_tokenizer

clean:
	rm -rf build
