# Robust Vision Under Label Noise

[中文说明](README.zh-CN.md)  ·  [Portfolio case study (中文)](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p4)

## Can loss correction help with noisy labels?

I injected 30% symmetric label noise into **1,000 Fashion-MNIST training examples** and compared cross-entropy, forward correction and Co-teaching with a fixed seed. I tracked accuracy on 500 clean test examples after each epoch.

Epoch-three accuracy was **40.8%, 39.6% and 39.0%**, respectively. Co-teaching reports the higher test score of two networks, an optimistic selection rule. This short single-seed run illustrates the workflow, not a definitive ranking.

![Clean accuracy at epoch three](assets/results.png)

[Noise injection](src/noise.py) · [Training methods](src/training.py) · [Streamlit](app.py) · [Tests](tests/)

Chart source for this run (generated locally): `results/fashion_mnist_{baseline,forward,coteaching}_noise_0.30.json`

Independent implementation inspired by a coursework topic. It uses public data and excludes original assignments, team materials and personal records.

## Project question

How much does synthetic label noise degrade image classification, and how do three training strategies compare when the test labels remain clean?

- **Baseline:** ordinary cross-entropy on noisy observed labels.
- **Forward loss correction:** optimises the observed-label likelihood using a known clean-to-observed transition matrix.
- **Co-teaching:** two models exchange their small-loss training examples.

## Public data policy

The project downloads source datasets afresh through `torchvision` into ignored local storage:

| Dataset | Use in this project | Source and conditions |
| --- | --- | --- |
| Fashion-MNIST | Default grayscale benchmark | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist), MIT License |
| CIFAR-10 | Optional RGB benchmark | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html); cite Krizhevsky (2009) |

The course-provided noisy-label `.npz` files are **not** used. This project independently injects symmetric label noise with a fixed seed, records both theoretical and empirical transition matrices, and keeps downloads and raw result logs out of Git.

## Run locally

Use a separate Python 3.11 or 3.12 environment in the repository root. Initial data download requires network access.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

# Three matched runs for the comparison above
python run_experiment.py --dataset fashion_mnist --method baseline --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500
python run_experiment.py --dataset fashion_mnist --method forward --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500
python run_experiment.py --dataset fashion_mnist --method coteaching --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500

python -m streamlit run app.py
python -m pytest
```

For a smoke test, run only the baseline command with `--epochs 1`. The dataset, method and noise rate determine the output filename. Rerun all three commands before comparing results.

## Example dashboard

![Completed local Fashion-MNIST comparison](assets/dashboard.png)

The screenshot is generated from three short, same-configuration Fashion-MNIST runs with 30% synthetic symmetric noise. It demonstrates the application workflow only, not a final performance claim.

## Reproducibility

- A single CLI controls dataset, method, noise level, subsets, epoch count, and seed.
- Symmetric noise never flips a label back to its original class.
- Results include the random seed, clean-test accuracy by epoch, and both transition matrices.
- Raw downloads and JSON results live under ignored `data/` and `results/` directories.
