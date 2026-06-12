# AlexNet on CIFAR-10 & MNIST

AlexNet, VGG and ResNet image classification on CIFAR-10 and MNIST in PyTorch.

## Requirements

- Python 3.8+
- `torch`, `torchvision`

CUDA is used automatically when available. The CIFAR-10 and MNIST datasets are
downloaded into `data/` on first run.

## Usage

Train on CIFAR-10 (100 epochs, saves the model to `CIFAR10.pkl`):

```bash
python train.py
```

Pick the architecture by editing the `net = ...` lines in `train.py`:

```python
# net = AlexNet()
# net = ResNet18()
net = VGG('VGG16')
```

Evaluate the saved model on the CIFAR-10 test set:

```bash
python test.py
```

Train and evaluate AlexNet on MNIST (standalone script, saves `MNIST.pkl`):

```bash
python mnist.py
```

On Windows, set `num_workers=0` in the DataLoader calls.

## Models

- `models/alexnet.py` — AlexNet downsized for 32×32 CIFAR-10 inputs (the
  original AlexNet layer dimensions are kept as inline comments)
- `models/vgg.py` — VGG11/13/16/19 with BatchNorm
- `models/resnet.py` — ResNet18/34/50/101/152
- `mnist.py` defines its own 1-channel AlexNet variant for 28×28 MNIST inputs

## Notes

Models are saved as whole pickled modules (`torch.save(net, ...)`), not
`state_dict`s. Loading requires the defining class to be importable, and on
PyTorch ≥ 2.6 `torch.load` needs `weights_only=False`.

## Acknowledgments

`models/vgg.py` and `models/resnet.py` are taken from
[kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) (MIT).

## License

[MIT](LICENSE)
