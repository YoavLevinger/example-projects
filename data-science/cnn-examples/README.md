# CNN examples

PyTorch convolutional neural network examples. Each example lives in its own folder with a notebook, dependencies, and any saved figures.

## Examples

| Folder | Notebook | Task |
| --- | --- | --- |
| [`celeb-a/`](celeb-a/) | [`CelebA_CNN.ipynb`](celeb-a/CelebA_CNN.ipynb) | Binary smile classification on CelebA |

## CelebA smile classification

The notebook trains three CNN architectures to predict the CelebA `Smiling` attribute, then compares reduced training data and extra data augmentation.

### Layout

```text
celeb-a/
  CelebA_CNN.ipynb    # training, evaluation, and analysis
  CelebA_CNN.png      # sample Model B predictions and training curves
  requirements.txt    # Python dependencies
```

The first notebook run downloads CelebA into `celeb-a/celeba/`. That download stays local: the official CelebA agreement does not allow redistributing the dataset.

### Setup

From `data-science/cnn-examples/celeb-a/`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook CelebA_CNN.ipynb
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

A CUDA GPU is used when available; otherwise training runs on CPU. The CelebA download is large, so the first run needs network access and disk space.

### What the notebook does

1. Downloads the public CelebA dataset through `torchvision.datasets.CelebA`.
2. Builds train, validation, and test loaders. Images are cropped, resized to 64x64, and normalized.
3. Trains three models for 30 epochs with Adam and `BCEWithLogitsLoss`:
   - **Model A**: two convolution + max-pool blocks
   - **Model B**: three convolution + average-pool blocks
   - **Model C**: three wider convolution + max-pool blocks
4. Repeats training on 4,000 samples, with and without extra augmentation (rotation and color jitter).

Saved results from the original notebook run:

| Experiment | Test accuracy |
| --- | --- |
| Model A | 90.01% |
| Model B | 88.52% |
| Model C | 91.05% |
| 4,000 samples, no extra augmentation | 89.04% |
| 4,000 samples, with extra augmentation | 88.68% |

Re-running the updated notebook will refresh these metrics.

![Model B classified images and training curves](celeb-a/CelebA_CNN.png)

The sample faces above come from CelebA. See the dataset note below.

### Dataset source and license

CelebA is the Large-scale CelebFaces Attributes dataset from MMLAB, The Chinese University of Hong Kong.

- Project page and agreement: [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
- The dataset is available for **non-commercial research purposes only**
- Images were obtained from the Internet and are not property of MMLAB
- Do not exploit any portion of the images or derived data for commercial purposes
- Do not further copy, publish, or distribute any portion of the CelebA dataset, except for internal use at a single site within the same organization

The celebrity images in the notebook and in `CelebA_CNN.png` are included for non-commercial educational illustration, with credit to the CelebA authors.

Citation:

```bibtex
@inproceedings{liu2015faceattributes,
  title     = {Deep Learning Face Attributes in the Wild},
  author    = {Liu, Ziwei and Luo, Ping and Wang, Xiaogang and Tang, Xiaoou},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year      = {2015}
}
```
