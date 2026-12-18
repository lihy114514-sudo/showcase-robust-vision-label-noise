# Publishing Checklist

- [ ] Confirm `git status` does not list `data/raw/`, `data/processed/`, or `results/`.
- [ ] Do not add COMP5328 notebooks, course instructions, supplied `.npz` files, grading files, or group submissions.
- [ ] Do not add the face datasets used in the other COMP5328 assignment.
- [ ] Keep Fashion-MNIST and CIFAR-10 downloads reproducible through torchvision rather than committing archives.
- [ ] Keep Fashion-MNIST MIT attribution and the CIFAR-10 citation in the README.
- [ ] Re-run `pytest` and a small `run_experiment.py` command before sharing.
- [ ] Review screenshots and result summaries so they are described as controlled benchmark runs, not deployment claims.
