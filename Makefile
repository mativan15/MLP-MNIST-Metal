SDK := macosx
CXX := xcrun -sdk $(SDK) clang++
METAL := xcrun -sdk $(SDK) metal
METALLIB := xcrun -sdk $(SDK) metallib

TARGET := mlp_mnist
METALLIB_OUT := mlp_kernels.metallib
AIR_OUT := mlp_kernels.air
SRC := $(wildcard src/*.cpp) $(wildcard src/*.mm)

CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fobjc-arc -x objective-c++
FRAMEWORKS := -framework Metal -framework Foundation -framework QuartzCore

.PHONY: all clean run

all: $(METALLIB_OUT) $(TARGET)

$(METALLIB_OUT): shaders/mlp_kernels.metal
	$(METAL) -c shaders/mlp_kernels.metal -o $(AIR_OUT)
	$(METALLIB) $(AIR_OUT) -o $(METALLIB_OUT)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) $(FRAMEWORKS) -o $(TARGET)

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET) $(AIR_OUT) $(METALLIB_OUT)
