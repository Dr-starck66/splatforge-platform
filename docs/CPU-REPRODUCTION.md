# SplatForge — CPU reproduction checklist

**Scope:** experimental 3D Gaussian Splatting CPU optimization on a deterministic synthetic COLMAP-text fixture; not a real-photo or CUDA performance benchmark.

## Reproduce the existing test

Use an isolated Python environment containing PyTorch (CPU), NumPy and Pillow. From the repository root:

```bash
python -m unittest discover -s tests -p 'test_cpu_colmap_trainer.py' -v
```

The test source creates five 32×32 synthetic views and twelve 3D points. It checks actual optimization loss reduction, a 32-byte-per-Gaussian output, missing-input rejection, and repeated artifact identity. No external dataset is needed for this fixture.

- [CPU trainer](../tools/train_colmap_cpu.py)
- [Deterministic tests](../tests/test_cpu_colmap_trainer.py)
- [CPU deployment configuration](../docker-compose.cpu.yml)
- [Repository dependency list](../requirements.txt) (the trainer also needs PyTorch; see CPU environment setup).

## Report an independent reproduction

Please open an issue containing Python/PyTorch versions, CPU and RAM, test command, output, runtime and any failures. Keep dataset and environment details explicit. A synthetic training loss is not evidence of real-world reconstruction quality. A useful next comparison is an independently licensed real multiview dataset with held-out views and a CPU baseline.

No software license is asserted by this checklist. Verify applicable permissions before redistribution or reuse.

[Back to project README](../README.md)
