# MNIST digit classification

Supervised multiclass classification example: predict which handwritten digit `0`–`9` appears in a 28x28 grayscale image.

The notebook trains a fully connected neural network in PyTorch on MNIST, holds out a validation split for hyperparameter search, and reports accuracy and cross-entropy loss. Images are flattened to 784-pixel vectors, so this is an MLP baseline rather than a convolutional model.

## Problem

| Item | Description |
| --- | --- |
| Task | 10-class classification |
| Target | Digit label `0`–`9` |
| Features | 28x28 grayscale pixels, flattened to 784 inputs |
| Dataset | MNIST: 60,000 train images and 10,000 test images |
| Model | Multilayer perceptron with configurable width, depth, and activation |

`ToTensor()` scales pixels to `[0, 1]`. No extra image normalization or augmentation is applied.

## Data science workflow

1. **Load.** Download MNIST with `torchvision.datasets.MNIST`. Keep the official 10,000-image test set unused during search.
2. **Sanity checks.** Scan train and test loaders for NaN values and plot a few labeled samples.
3. **Split.** Hold out 20% of the 60,000 training images as validation (`random_split` after seed 1). Train on the remaining 48,000.
4. **Model.** Flatten the image, pass it through one or more hidden linear layers with a chosen activation, then a 10-way `Softmax` output.
5. **Train.** Mini-batch training with `CrossEntropyLoss`. Track loss and accuracy on train and validation each epoch.
6. **Hyperparameter search.** Start from a baseline (`hidden_sizes=[32, 16]`, 15 epochs, batch size 64, Adam, ReLU, learning rate 0.001). Change one factor at a time: epochs, batch size, learning rate, layer width, activation, and optimizer. Keep a change only when validation loss improves.
7. **Select and test.** Rank runs by validation accuracy, then retrain the best run that does not reach 100% validation accuracy and evaluate it on the held-out test set.

The saved notebook run selects hidden sizes `[64, 32]`, 30 epochs, batch size 64, Adam, Tanh, and learning rate 0.001. On the final test evaluation that run reached train accuracy 0.9920, validation accuracy 0.9686, and test accuracy 0.9691, with test loss 1.4924.

SGD with the same remaining settings collapsed to about 37.5% validation accuracy, which shows that optimizer choice dominates this small MLP.

![Selected model loss and accuracy curves](Classifying_MNIST_handwritten_digits.png)

The plot shows train, validation, and test loss and accuracy for the selected model. Validation and test curves stay close, while training accuracy keeps rising, which is mild overfitting on this baseline.

## Layout

```text
mnist-digit-classification/
  Classifying_MNIST_handwritten_digits.ipynb    # loading, search, training, and analysis
  Classifying_MNIST_handwritten_digits.png      # selected-model loss and accuracy curves
  requirements.txt
  README.md
```

## Setup

From `data-science/mnist-digit-classification/`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Classifying_MNIST_handwritten_digits.ipynb
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The first run needs network access to download MNIST into a local `MNIST/` folder.

## Dataset source and license

- Source: [MNIST handwritten digit database](http://yann.lecun.com/exdb/mnist/), Yann LeCun, Corinna Cortes, and Christopher J.C. Burges
- License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- Citation: LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.

Yann LeCun and Corinna Cortes hold the copyright of MNIST, which is a derivative work from original NIST datasets. Sample digits shown in the notebook are included with attribution to the MNIST authors.
