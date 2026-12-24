# Variational Imaging with Total Deep Variation: A Foundational Regularizer for Inverse Problems

This repo provides the implmentation corresponding the this paper: [https://arxiv.org/abs/2612.39524](https://arxiv.org/abs/2612.39524)

It contains weights and evaluation code for the TDV and GSTDV reconstruction. Over time we will add more examples and also the training code. Currently the following problems are supported:

- Inpainting (color/gray)
- Gaussian Deblurring (color/gray, easy/medium/hard)
- Motion Deblurring (color/gray, easy/medium/hard)
- super resolution (color/gray, x2/x4)
- CT (gray, Gaussian noise)

## Usage

Install the preliminaries, e.g., with conda:

```
conda env create -f environment.yaml
```

Then the reconstruction code is contained in the notebook `evaluation_tdv_and_gstdv.ipynb`. All datasets come with an download option and download automatically.

## Citation

If you find this implementation helpful consider to cite

```
@article{variational_TDV,
  title={Variational Imaging with Total Deep Variation: A Foundational Regularizer for Inverse Problems},
  author={Hertrich, Johannes and Kobler, Erich and Krimbacher, Lisa and Neumayer, Sebastian},
  journal={arXiv preprint arXiv:2612.39524},
  year={2026}
}

```
