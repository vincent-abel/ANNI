CC=gcc -g
# `make` with no target builds ./anni (the per-object rules below come first).
.DEFAULT_GOAL := all
# Include roots: net/ (neural network), num/ (numerical engine), lang/ (language model), cli/.
INCLUDES=-I. -Inet -Inum -Ilang -Icli -Icompat
# OPT=-O2 enables auto-vectorization on contiguous ann_dot / mat_mul loops.
OPT ?= -O2
OPENMP ?= -fopenmp
# ARCH may add -mavx2 / -mavx512f when the host supports it.
ARCH ?=
# Ncurses control tower: enabled when headers are present.
# The wide library shows accents; the plain one is the fallback.
NCURSES_CFLAGS=
NCURSES_LIBS=
NCURSES_LIB:=$(shell echo 'int main(void){return 0;}' | $(CC) -x c - -lncursesw -o /dev/null 2>/dev/null && echo -lncursesw || echo -lncurses)
ifneq ($(wildcard /usr/include/ncurses.h),)
NCURSES_CFLAGS=-DANN_NCURSES
NCURSES_LIBS=$(NCURSES_LIB)
else ifneq ($(wildcard /usr/include/ncurses/curses.h),)
NCURSES_CFLAGS=-DANN_NCURSES -I/usr/include/ncurses
NCURSES_LIBS=$(NCURSES_LIB)
endif
BUILD_FLAGS=$(strip $(OPT) $(OPENMP) $(ARCH) $(NCURSES_CFLAGS))
CFLAGS=-W -Wall -ansi -pedantic -std=c99 $(OPT) $(OPENMP) $(ARCH) $(INCLUDES) $(NCURSES_CFLAGS) -DANN_BUILD_FLAGS='"$(BUILD_FLAGS)"'
LDFLAGS=-lm $(OPENMP) $(NCURSES_LIBS)
EXEC=anni
OBJDIR=objects

NET_SRC=net/neuron.c net/layer.c net/dataset.c net/optim.c net/serialize.c
NUM_SRC=num/vec.c num/mat.c num/tensor.c num/ops.c num/arena.c num/simd.c num/gpu_stub.c
NVCC ?= nvcc
CUDA_OBJ=$(OBJDIR)/gpu_cuda.o
LANG_SRC=lang/tokenize.c lang/vocab.c lang/bpe.c lang/embed.c lang/posenc.c lang/attn.c lang/ffn.c lang/layernorm.c lang/resid.c lang/block.c lang/lm.c lang/generate.c lang/gradutil.c lang/lm_adam.c lang/dataset_text.c lang/dataset_stream.c lang/lm_serialize.c lang/lm_train.c lang/lm_bench.c lang/lm_info.c lang/hellaswag.c lang/quant.c lang/decode.c
CLI_SRC=cli/tower.c cli/chat_session.c cli/chat_ui.c
LIB_SRC=$(NET_SRC) $(NUM_SRC) $(LANG_SRC)
LIB_OBJ=$(patsubst %.c,$(OBJDIR)/%.o,$(notdir $(LIB_SRC)))
CLI_OBJ=$(OBJDIR)/tower.o $(OBJDIR)/chat_session.o $(OBJDIR)/chat_ui.o
MAIN_OBJ=$(OBJDIR)/main.o
OBJ=$(LIB_OBJ) $(CLI_OBJ) $(MAIN_OBJ)
TEST=tests/test_ann
GUI=gui/ann-gui

# Map basename.o -> source path
$(OBJDIR)/neuron.o: net/neuron.c
$(OBJDIR)/layer.o: net/layer.c
$(OBJDIR)/dataset.o: net/dataset.c
$(OBJDIR)/optim.o: net/optim.c
$(OBJDIR)/serialize.o: net/serialize.c
$(OBJDIR)/vec.o: num/vec.c
$(OBJDIR)/mat.o: num/mat.c
$(OBJDIR)/tensor.o: num/tensor.c
$(OBJDIR)/ops.o: num/ops.c
$(OBJDIR)/arena.o: num/arena.c
$(OBJDIR)/simd.o: num/simd.c
$(OBJDIR)/gpu_stub.o: num/gpu_stub.c
$(OBJDIR)/tokenize.o: lang/tokenize.c
$(OBJDIR)/vocab.o: lang/vocab.c
$(OBJDIR)/bpe.o: lang/bpe.c
$(OBJDIR)/embed.o: lang/embed.c
$(OBJDIR)/posenc.o: lang/posenc.c
$(OBJDIR)/attn.o: lang/attn.c
$(OBJDIR)/ffn.o: lang/ffn.c
$(OBJDIR)/layernorm.o: lang/layernorm.c
$(OBJDIR)/resid.o: lang/resid.c
$(OBJDIR)/block.o: lang/block.c
$(OBJDIR)/lm.o: lang/lm.c
$(OBJDIR)/generate.o: lang/generate.c
$(OBJDIR)/gradutil.o: lang/gradutil.c
$(OBJDIR)/lm_adam.o: lang/lm_adam.c
$(OBJDIR)/hellaswag.o: lang/hellaswag.c
$(OBJDIR)/dataset_text.o: lang/dataset_text.c
$(OBJDIR)/dataset_stream.o: lang/dataset_stream.c
$(OBJDIR)/lm_train.o: lang/lm_train.c
$(OBJDIR)/lm_serialize.o: lang/lm_serialize.c
$(OBJDIR)/lm_bench.o: lang/lm_bench.c
$(OBJDIR)/lm_info.o: lang/lm_info.c
$(OBJDIR)/quant.o: lang/quant.c
$(OBJDIR)/kv.o:
$(OBJDIR)/decode.o: lang/decode.c
$(OBJDIR)/tower.o: cli/tower.c
$(OBJDIR)/chat_session.o: cli/chat_session.c
$(OBJDIR)/chat_ui.o: cli/chat_ui.c
$(OBJDIR)/main.o: main.c

all: $(EXEC) ann

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)/%.o: | $(OBJDIR)
	$(CC) -o $@ -c $(firstword $(filter %.c,$^)) $(CFLAGS)

anni: $(OBJ)
	$(CC) -o $@ $^ $(LDFLAGS)

# Compat symlink so scripts using ./ann keep working.
ann: anni
	ln -sfn anni ann

# Unit tests rebuild the library with a small LM so make test stays fast on CPU.
TEST_LM_FLAGS=-DLM_DEFAULT_D_MODEL=64 -DLM_DEFAULT_N_HEADS=4 -DLM_DEFAULT_D_FF=256 -DLM_DEFAULT_N_BLOCKS=2
TEST_OBJDIR=$(OBJDIR)/test
TEST_LIB_OBJ=$(patsubst $(OBJDIR)/%,$(TEST_OBJDIR)/%,$(LIB_OBJ))
vpath %.c net num lang cli

$(TEST_OBJDIR):
	mkdir -p $(TEST_OBJDIR)

$(TEST_OBJDIR)/%.o: %.c | $(TEST_OBJDIR)
	$(CC) -o $@ -c $< $(CFLAGS) $(TEST_LM_FLAGS)

$(TEST): tests/test_ann.c $(TEST_LIB_OBJ) $(TEST_OBJDIR)/chat_session.o
	$(CC) $(CFLAGS) $(TEST_LM_FLAGS) -o $@ tests/test_ann.c $(TEST_LIB_OBJ) \
	    $(TEST_OBJDIR)/chat_session.o $(LDFLAGS)

test: $(TEST)
	./$(TEST)

# GPU regression checks (small LM + real CUDA backend). Needs nvcc; < 1 GB VRAM.
TEST_GPU=tests/test_gpu
TEST_GPU_OBJDIR=$(OBJDIR)/test-gpu
TEST_GPU_LIB_OBJ=$(patsubst $(OBJDIR)/%,$(TEST_GPU_OBJDIR)/%,$(filter-out $(OBJDIR)/gpu_stub.o,$(LIB_OBJ)))

$(TEST_GPU_OBJDIR):
	mkdir -p $(TEST_GPU_OBJDIR)

$(TEST_GPU_OBJDIR)/%.o: %.c | $(TEST_GPU_OBJDIR)
	$(CC) -o $@ -c $< $(CFLAGS) $(TEST_LM_FLAGS)

$(TEST_GPU_OBJDIR)/gpu_cuda.o: num/gpu_cuda.cu | $(TEST_GPU_OBJDIR)
	$(NVCC) $(CUDA_NVCC_FLAGS) $(TEST_LM_FLAGS) -c num/gpu_cuda.cu -o $@

$(TEST_GPU): tests/test_gpu.c $(TEST_GPU_LIB_OBJ) $(TEST_GPU_OBJDIR)/gpu_cuda.o
	$(CC) $(CFLAGS) $(TEST_LM_FLAGS) -o $@ tests/test_gpu.c $(TEST_GPU_LIB_OBJ) \
	    $(TEST_GPU_OBJDIR)/gpu_cuda.o $(LDFLAGS) $(CUDA_LIBS) -lstdc++

test-gpu: $(TEST_GPU)
	./$(TEST_GPU)

gui: $(GUI)

$(GUI): gui/bridge.c $(LIB_SRC) main.h
	$(CC) $(CFLAGS) -o $@ gui/bridge.c $(LIB_SRC) $(LDFLAGS)

run-gui: gui
	python3 gui/server.py

# Real corpus (never vendored): Simple English Wikipedia slice -> data/wiki_simple.txt.
# Override with WIKI_LANG=en MAX_MB=500 WIKI_DUMP=YYYYMMDD; see docs/real-corpora-scale.md.
data-wiki:
	./scripts/fetch_wiki.sh

.PHONY: clean mrproper test test-gpu gui run-gui all cuda data-wiki autotrain \
	autotrain-cpu cuda-autotrain

# AT1: opinionated ./autotrain — CUDA by default (Target path is GPU-first).
autotrain: cuda-autotrain

# CPU stub only (teaching / no nvcc). Prefer `make autotrain` on a CUDA box.
autotrain-cpu: $(LIB_OBJ) autotrain.c
	$(CC) $(CFLAGS) -o autotrain autotrain.c $(LIB_OBJ) $(LDFLAGS)

cuda-autotrain: $(filter-out $(OBJDIR)/gpu_stub.o,$(LIB_OBJ)) $(CUDA_OBJ) autotrain.c
	@if ! command -v $(NVCC) >/dev/null 2>&1; then \
		echo "nvcc not found; cannot build CUDA autotrain (try: make autotrain-cpu)"; \
		exit 1; \
	fi
	$(CC) $(CFLAGS) -o autotrain autotrain.c \
	    $(filter-out $(OBJDIR)/gpu_stub.o,$(LIB_OBJ)) $(CUDA_OBJ) \
	    $(LDFLAGS) $(CUDA_LIBS)
	@echo "built CUDA ./autotrain (backend will be reported at runtime)"

# Optional CUDA build: replaces gpu_stub.o with gpu_cuda.o (requires nvcc).
# ANN_CUBLAS=1 (default) links cuBLAS for GEMM; set ANN_CUBLAS=0 for teaching kernels only.
# Toolkit: /usr/local first (CUDA 13.x, then the default one), then an unpacked
# copy in $HOME. Override with `make cuda CUDA_HOME=/path/to/cuda`.
ANN_CUBLAS ?= 1
CUDA_HOME ?= $(firstword \
	$(wildcard /usr/local/cuda-13*) \
	$(wildcard /usr/local/cuda) \
	$(wildcard $(HOME)/cuda13/usr/local/cuda-13*) \
	$(wildcard $(HOME)/cuda13/usr/local/cuda) \
	$(wildcard $(HOME)/cuda12/usr/local/cuda-12.8))
ifneq ($(wildcard $(CUDA_HOME)/bin/nvcc),)
NVCC := $(CUDA_HOME)/bin/nvcc
CUDA_INC := -I$(CUDA_HOME)/include
CUDA_LDFLAGS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64
# Build for the oldest card in this machine (12.0 -> sm_120, 8.9 -> sm_89), if
# the toolkit knows it; else let nvcc pick. Override: `make cuda GPU_CAP=8.9`.
GPU_CAP ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -V | head -1)
GPU_SM := $(subst .,,$(GPU_CAP))
CUDA_ARCH_FLAG := $(if $(GPU_SM),$(shell $(NVCC) --list-gpu-arch 2>/dev/null | grep -qx compute_$(GPU_SM) && echo -arch=sm_$(GPU_SM)))
else
CUDA_INC :=
CUDA_LDFLAGS :=
CUDA_ARCH_FLAG :=
endif
CUDA_NVCC_FLAGS=-O3 -I. -Inum -Ilang -Icompat $(CUDA_INC) $(CUDA_ARCH_FLAG) --use_fast_math
CUDA_LIBS=$(CUDA_LDFLAGS) -lcudart
ifeq ($(ANN_CUBLAS),1)
CUDA_NVCC_FLAGS+=-DANN_CUBLAS
CUDA_LIBS+=-lcublas -lcublasLt
endif

cuda: $(filter-out $(OBJDIR)/gpu_stub.o,$(OBJ)) $(CUDA_OBJ)
	@if ! command -v $(NVCC) >/dev/null 2>&1 && [ ! -x "$(NVCC)" ]; then \
		echo "nvcc not found; keeping CPU stub (make / make test still work)"; \
		exit 1; \
	fi
	$(CC) -o $(EXEC) $(filter-out $(OBJDIR)/gpu_stub.o,$^) $(LDFLAGS) $(CUDA_LIBS) -lstdc++
	ln -sfn anni ann

$(CUDA_OBJ): num/gpu_cuda.cu | $(OBJDIR)
	$(NVCC) $(CUDA_NVCC_FLAGS) -c num/gpu_cuda.cu -o $@

# Latent space viewer. LATENT_LM_FLAGS must match the checkpoint, sizes being
# compile-time; these are the 555M run's. Own objects, built for this CPU.
LATENT_LM_FLAGS ?= -DLM_DEFAULT_D_MODEL=1536 -DLM_DEFAULT_N_HEADS=24 -DLM_DEFAULT_D_FF=6272 -DLM_DEFAULT_N_BLOCKS=14
LATENT_OBJDIR=objects-latent
LATENT_LIB_OBJ=$(patsubst $(OBJDIR)/%,$(LATENT_OBJDIR)/%,$(LIB_OBJ))
LATENT_FLAGS=$(filter-out -ansi -pedantic,$(CFLAGS)) -O3 -ffast-math -Ilatent -march=native -D_GNU_SOURCE $(LATENT_LM_FLAGS)

$(LATENT_OBJDIR):
	mkdir -p $(LATENT_OBJDIR)

$(LATENT_OBJDIR)/%.o: %.c | $(LATENT_OBJDIR)
	$(CC) -o $@ -c $< $(LATENT_FLAGS)

anni-probe: latent/probe.c latent/npy.c latent/npy.h $(LATENT_LIB_OBJ)
	$(CC) $(LATENT_FLAGS) -o $@ latent/probe.c latent/npy.c $(LATENT_LIB_OBJ) $(LDFLAGS)

# Same program on the GPU, for models the CPU is too slow for.
anni-probe-cuda: latent/probe.c latent/npy.c latent/npy.h $(filter-out $(OBJDIR)/gpu_stub.o,$(LIB_OBJ)) $(CUDA_OBJ)
	$(CC) $(LATENT_FLAGS) -o $@ latent/probe.c latent/npy.c 	    $(filter-out $(OBJDIR)/gpu_stub.o,$(LIB_OBJ)) $(CUDA_OBJ) $(LDFLAGS) $(CUDA_LIBS) -lstdc++

IMGUI_DIR=latent/third_party/cimgui
IMGUI_SRC=$(IMGUI_DIR)/cimgui.cpp $(IMGUI_DIR)/cimgui_impl.cpp $(IMGUI_DIR)/imgui/imgui.cpp \
    $(IMGUI_DIR)/imgui/imgui_draw.cpp $(IMGUI_DIR)/imgui/imgui_demo.cpp $(IMGUI_DIR)/imgui/imgui_tables.cpp \
    $(IMGUI_DIR)/imgui/imgui_widgets.cpp $(IMGUI_DIR)/imgui/backends/imgui_impl_glfw.cpp \
    $(IMGUI_DIR)/imgui/backends/imgui_impl_opengl3.cpp
IMGUI_FLAGS=-O2 -I$(IMGUI_DIR) -I$(IMGUI_DIR)/imgui -I$(IMGUI_DIR)/imgui/backends \
    -DIMGUI_IMPL_API='extern "C"' -DCIMGUI_USE_GLFW -DCIMGUI_USE_OPENGL3

$(LATENT_OBJDIR)/imgui.a: scripts/latent_deps.sh | $(LATENT_OBJDIR)
	scripts/latent_deps.sh
	rm -rf $(LATENT_OBJDIR)/imgui && mkdir -p $(LATENT_OBJDIR)/imgui
	for f in $(IMGUI_SRC); do \
	    g++ $(IMGUI_FLAGS) -c $$f -o $(LATENT_OBJDIR)/imgui/$$(basename $$f .cpp).o || exit 1; \
	done
	ar rcs $@ $(LATENT_OBJDIR)/imgui/*.o

anni-latent: latent/viewer.c latent/project.c latent/project.h latent/npy.c latent/npy.h $(LATENT_OBJDIR)/imgui.a
	$(CC) -O3 -ffast-math -std=gnu99 -fopenmp -march=native -W -Wall -Ilatent -I$(IMGUI_DIR) -I$(IMGUI_DIR)/generator/output \
	    -o $@ latent/viewer.c latent/project.c latent/npy.c $(LATENT_OBJDIR)/imgui.a \
	    -lglfw -lGL -lm -lstdc++

latent: anni-probe anni-latent

# Every object and test rebuilds when any project header changes (the seam
# headers and .inc files of the run1b work are included across modules).
HDRS=$(wildcard net/*.h num/*.h num/*.cuh num/*.inc lang/*.h cli/*.h compat/*.h main.h tests/*.inc)
$(OBJ) $(CUDA_OBJ) $(TEST_LIB_OBJ) $(TEST_OBJDIR)/chat_session.o \
    $(TEST_GPU_LIB_OBJ) $(TEST_GPU_OBJDIR)/gpu_cuda.o $(TEST) $(TEST_GPU): $(HDRS)

clean:
	rm -rf $(OBJDIR) $(LATENT_OBJDIR)

mrproper: clean
	rm -rf $(EXEC) ann anni-probe anni-latent
	rm -rf $(TEST)
	rm -rf $(GUI)
	rm -rf autotrain
	rm -rf *~
