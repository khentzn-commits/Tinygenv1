#!/bin/sh
# Compile and run the engine checks with a plain JDK (no Android SDK needed).
#   ./run.sh grad       numerical gradient check of the hand-written backprop
#   ./run.sh learn 400  tiny training run on synthetic shapes + prompt-steering test
#   ./run.sh speed      timing for both model presets
set -e
cd "$(dirname "$0")"
OUT=${TMPDIR:-/tmp}/tinygen_engine_build
mkdir -p "$OUT"
javac -d "$OUT" ../app/src/main/java/com/tinygen/v1/engine/TinyDiffusion.java EngineTest.java
java -cp "$OUT" com.tinygen.v1.engine.EngineTest "$@"
