#!/bin/bash
# Runs all Part 5 experiments. Common hyperparameters for every run:
# Adam lr=1e-3, L2 reg=1e-4, bs=128, 300 train batches/epoch (38400 imgs),
# 9600 test imgs, up to 30 epochs, early stopping after 4 epochs, H=512,
# pool_every = ceil(N/3) where N = total number of conv layers.
COMMON="--bs-train 128 --batches 300 --epochs 30 --early-stopping 4 --lr 1e-3 --reg 1e-4 -H 512 --seed 42"

run() { # name model L K...
  local name=$1 model=$2 L=$3; shift 3
  local N=$(( L * $# )); local P=$(( (N + 2) / 3 ))
  python -m hw2.experiments run-exp -n "$name" -M "$model" -L "$L" -K "$@" -P "$P" $COMMON
}

for K in 32 64; do for L in 2 4 8 16; do run exp1_1 cnn $L $K; done; done
for L in 2 4 8; do for K in 32 64 128; do run exp1_2 cnn $L $K; done; done
for L in 2 3 4; do run exp1_3 cnn $L 64 128 256; done
for L in 8 16 32; do run exp1_4 resnet $L 32; done
for L in 2 4 8; do run exp1_4 resnet $L 64 128 256; done
for L in 3 6 9 12; do run exp2 ycn $L 32 64 128; done
