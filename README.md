# MNIST Digit Classifier

A simple feedforward neural network built with PyTorch that classifies handwritten digits (0–9) from the MNIST dataset, achieving ~98% test accuracy. Trained locally on Apple Silicon (M2) using PyTorch's MPS backend.

## Overview

This project implements an end-to-end digit classification pipeline: loading and preprocessing the MNIST dataset, building a fully-connected neural network, training it, evaluating accuracy, and running inference on new images. Built as a hands-on introduction to core PyTorch and deep learning concepts.

## Dataset

- **Source:** MNIST (via `torchvision.datasets`)
- **Size:** 60,000 training images, 10,000 test images
- **Format:** 28×28 grayscale images, digits 0–9
- **Preprocessing:** Pixel values normalized from [0, 255] to [0.0, 1.0] using `ToTensor()`

## Model Architecture

A fully-connected (feedforward) neural network: