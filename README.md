# MobileNetV2 Compression on CIFAR-10

Comparing post-training quantization (PTQ), quantization-aware training (QAT) and pruning on MobileNetV2, measured by accuracy, model size and CPU latency.

## Motivation

Deploying deep learning models on edge devices requires shrinking them without losing too much accuracy. This project applies common compression techniques to the same baseline model and measures the trade-offs under identical conditions, so the effect of each method can be compared directly.

## What is in this repo

| Method | Description |
|---|---|
| Baseline | MobileNetV2 (ImageNet weights) fine-tuned on CIFAR-10, float32 |
| PTQ (int8) | Post-training static quantization with a small calibration set |
| QAT (int8) | Quantization-aware fine-tuning, then conversion to int8 |
| Pruning | Global L1 unstructured pruning at 30%, 50% and 70%, followed by fine-tuning |
| Pruning + int8 | Pruned model combined with quantization |
| Distillation (optional) | Smaller student MobileNet trained from a larger teacher |

## Results

> Fill in after running the experiments. Numbers below are placeholders.

| Model | Top-1 Acc. (%) | Size (MB) | Non-zero params | Latency (ms, CPU, batch=1) |
|---|---|---|---|---|
| Float32 baseline | TBD | TBD | TBD | TBD |
| PTQ int8 | TBD | TBD | TBD | TBD |
| QAT int8 | TBD | TBD | TBD | TBD |
| Pruned 30% | TBD | TBD | TBD | TBD |
| Pruned 50% | TBD | TBD | TBD | TBD |
| Pruned 70% | TBD | TBD | TBD | TBD |
| Pruned 50% + int8 | TBD | TBD | TBD | TBD |

Trade-off plot: `results/tradeoff.png` (accuracy vs. latency / size)

## Setup

- Dataset: CIFAR-10, images resized to 128x128, ImageNet normalization
- Framework: PyTorch / torchvision (version: TBD)
- Training: Adam, lr 1e-3 (baseline), 1e-4 (QAT and pruning fine-tuning)
- Hardware used for latency: TBD (CPU model, threads = 1)

### Measurement protocol

- **Accuracy:** full CIFAR-10 test set
- **Size:** size of the saved model file on disk
- **Latency:** CPU, batch size 1, single thread, 20 warm-up runs, median of 100+ runs
- **Non-zero parameters:** counted separately, since unstructured pruning does not reduce file size by itself

## Usage

```bash
git clone https://github.com/<your-username>/mobilenet-compression-cifar10.git
cd mobilenet-compression-cifar10
pip install -r requirements.txt
```

Run the notebooks in order (Google Colab with a T4 GPU is enough):

1. `01_baseline.ipynb` : fine-tune the float32 model and set up the measurement functions
2. `02_ptq.ipynb` : post-training quantization
3. `03_qat.ipynb` : quantization-aware training
4. `04_pruning.ipynb` : pruning and fine-tuning
5. `05_distillation.ipynb` : optional knowledge distillation
6. `06_report.ipynb` : results table and plots

## Key findings

> Write your own conclusions after the experiments. Suggested questions:
> - How much accuracy did PTQ lose, and did QAT recover it?
> - How much did int8 reduce model size and latency?
> - Did unstructured pruning improve latency or file size? Why or why not?
> - Which method gave the best accuracy / efficiency trade-off?

## Limitations

- Latency was measured on a general-purpose CPU, not on a microcontroller or NPU; results may differ on target hardware.
- Unstructured pruning needs sparse-aware kernels or hardware to translate into real speedups.
- Results come from a single dataset and a single run per configuration (no confidence intervals).

## Next steps

- Deploy a smaller quantized model on an STM32 using STM32Cube.AI
- Export to ONNX / TFLite and compare runtimes
- Try structured pruning and hardware-aware architecture search

## References

- Howard et al., *MobileNets*; Sandler et al., *MobileNetV2*
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*
- Han et al., *Deep Compression*
- Hinton et al., *Distilling the Knowledge in a Neural Network*
- MIT 6.5940: TinyML and Efficient Deep Learning Computing (Song Han)

## License

MIT
