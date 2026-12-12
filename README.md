# MWSA: Mongol Warfare Strategy Algorithm

Python implementation of the **Mongol Warfare Strategy Algorithm (MWSA)**, a metaheuristic inspired by the feigned-retreat and encirclement tactics of the Mongol army, used for parameter optimization of Elliptic Curve Cryptography (ECC). The repository includes GA and PSO baselines and a standard benchmark suite (F1-F11).

## Usage

```bash
pip install numpy matplotlib
python mwsa_benchmark.py --plot
python mwsa_benchmark.py --quick
python mwsa_benchmark.py --funcs F1 F7 F8 --runs 10 --iters 300
```

MWSA can also be called directly:

```python
import mwsa_benchmark as mb

func, lb, ub, _ = mb.BENCHMARKS["F7"]
x_best, f_best, curve = mb.mwsa(func, dim=30, lb=lb, ub=ub, pop_size=30, max_iter=500, seed=1)
```

The ECC parameter optimization simulation reported in the paper is available in the [Google Colab notebook](https://colab.research.google.com/drive/1s8UzuXgxNWJpa6WwSXVU906XYzzwuicZ).

## Citation

If you use this code, please cite:

L. Nurcahyo, H. H. Nuha, H. Pratiwi, and K. Sofi, "Mongol warfare strategy algorithm (MWSA) for parameter optimization of elliptic curve cryptography," in *Proc. 2026 Int. Conf. Artif. Intell. Learn. Optim. (ICoAILO)*, 2026.

```bibtex
@inproceedings{nurcahyo2026mwsa,
title = {Mongol Warfare Strategy Algorithm ({MWSA}) for Parameter Optimization of Elliptic Curve Cryptography},
author = {Nurcahyo, Lintang and Nuha, Hilal H. and Pratiwi, Heny and Sofi, Khalis},
booktitle = {Proc. 2026 Int. Conf. Artif. Intell. Learn. Optim. ({ICoAILO})},
year = {2026}
}
```
