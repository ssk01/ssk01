CXX = c++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -Wpedantic

.PHONY: all test bench trace sanitize asan diagnose sweep
all: build/demo
build/demo: demo.cpp cache.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) demo.cpp -o $@
test: build/demo
	./build/demo test
bench: build/demo
	@mkdir -p results
	./build/demo bench > results/benchmark.csv
trace: build/demo
	./build/demo trace
sanitize:
	@mkdir -p build
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=undefined -fno-sanitize-recover=all demo.cpp -o build/demo-ubsan
	./build/demo-ubsan test
asan:
	@mkdir -p build
	$(CXX) -std=c++17 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer demo.cpp -o build/demo-asan
	./build/demo-asan test

diagnose: build/demo
	@mkdir -p results
	./build/demo diagnose > results/phase-recovery.csv

sweep: build/demo
	@mkdir -p results
	./build/demo sweep > results/capacity-sweep.csv
