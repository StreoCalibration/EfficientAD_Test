# Directory Overview

This directory contains research and implementation notes for the "EfficientAD" visual anomaly detection algorithm. The primary goal of the project is to build a system for detecting defects in PCB and semiconductor wafers with high speed and accuracy.

# Key Files

*   **`doc/EfficientAD 논문 분석 및 구현_.md`**: A detailed analysis of the EfficientAD paper. It covers the core architecture (Student-Teacher framework, Autoencoder), the "Loss-induced asymmetry" training strategy, performance benchmarks against other models, and a practical implementation guide using the `anomalib` library.
*   **`doc/EfficientAD 구현을 위한 4+1 View 아키텍처 설계.md`**: A software architecture document for implementing the EfficientAD algorithm in an industrial setting (specifically for AOI equipment). It uses the 4+1 View model to describe the logical, process, development, and physical views of the system, along with key use-case scenarios.

# Usage

The documents in this directory serve as the primary reference for understanding and implementing the EfficientAD algorithm. They provide the theoretical background from the original paper and a practical guide for building and deploying the system using modern deep learning frameworks.
