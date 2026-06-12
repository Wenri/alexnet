# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

PyTorch image-classification experiments: AlexNet/VGG/ResNet on CIFAR-10, plus a standalone AlexNet-on-MNIST script. No build system, test suite, or linter — just three runnable scripts. Requires `torch` and `torchvision`; CUDA is used automatically when available. Datasets download into `data/` on first run (`download=True`); `data/` and the saved `*.pkl` models are gitignored.

## Commands

- `python train.py` — train on CIFAR-10 (100 epochs), saves the whole model to `CIFAR10.pkl`
- `python test.py` — evaluate `CIFAR10.pkl` on the CIFAR-10 test set
- `python mnist.py` — self-contained MNIST run: trains its own AlexNet variant (20 epochs), saves `MNIST.pkl`, then evaluates

On Windows, set `num_workers=0` in the DataLoaders (noted in code comments).

## Architecture

Two independent pipelines:

1. **CIFAR-10** (`train.py` → `CIFAR10.pkl` → `test.py`): uses the `models/` package. The architecture is selected by editing the commented `net = ...` lines in `train.py` (currently `VGG('VGG16')`; `AlexNet()` and `ResNet18()` are the alternatives).
2. **MNIST** (`mnist.py`): fully standalone — defines its own inline AlexNet variant (1-channel 28×28 input, `256*3*3` flatten) that is distinct from `models/alexnet.py` (3-channel 32×32 input, `256*4*4` flatten).

`models/` contents: `alexnet.py` is a custom AlexNet downsized for 32×32 inputs (kernel sizes and FC widths reduced; original AlexNet dimensions kept as inline comments); `vgg.py` and `resnet.py` are the standard kuangliu/pytorch-cifar implementations (BatchNorm, 10-class heads).

Serialization gotcha: scripts save/load **entire pickled models** (`torch.save(net, ...)`), not `state_dict`s. Loading requires the defining class to be importable under the same module path as at save time, and on PyTorch ≥ 2.6 `torch.load` needs `weights_only=False` for these files.
