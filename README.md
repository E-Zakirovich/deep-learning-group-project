# Deep Learning Group Project — Image Classification with CNNs

A comparison of classic and modern convolutional neural networks on the same
image-classification task, implemented in **PyTorch**. Every model is trained and
evaluated on identical data with the same pipeline, so the results can be compared
fairly.

> 🚧 **Status: in progress.** Model definitions are being added; the training
> pipeline and experiments come next. See [Progress](#progress).

---

## Team

| Member | GitHub | Branch | Responsibility |
|---|---|---|---|
| Laylo | [@Laylo123](https://github.com/Laylo123) | `laylo` | LeNet-5, AlexNet |
| Gulyuz | [@IGulyuz](https://github.com/IGulyuz) | `igulyuz` | GoogLeNet |
| Samira | [@samirakhon1112](https://github.com/samirakhon1112) | `samira` | ResNet-50 |
| Nozimjon | [@Nozimjon007](https://github.com/Nozimjon007) | `nozimjon` | _TBD_ |
| Azamat | [@E-Zakirovich](https://github.com/E-Zakirovich) | `zakirovich` | _TBD_ |

---

## Models

| Model | Year | File | Input | Key idea | Status |
|---|---:|---|---|---|:---:|
| LeNet-5 | 1998 | `models/lenet.py` | 32×32 | First practical CNN: conv → pool → fully connected | ✅ |
| AlexNet | 2012 | `models/alexnet.py` | 224×224 | Deep CNN with ReLU and dropout | ✅ |
| GoogLeNet | 2014 | `models/googlenet.py` | 224×224 | Inception blocks: parallel 1×1 / 3×3 / 5×5 convolutions | ✅ |
| ResNet-50 | 2015 | `models/resnet.py` | 224×224 | Residual (skip) connections with bottleneck blocks | ✅ |
| ConvNeXt-Tiny | 2022 | `models/convnexttinynet.py` | 224×224 | Modernised CNN design, ImageNet-pretrained | ⏳ |
| Custom net | — | `models/costumnet.py` | _TBD_ | Our own architecture | ⏳ |

---

## Project structure

```
.
├── main.py            # entry point: train / evaluate a chosen model   (planned)
├── configs.py         # shared settings: image size, lr, batch size     (planned)
├── metrics.py         # accuracy, precision / recall / F1, confusion    (planned)
├── models/
│   ├── lenet.py
│   ├── alexnet.py
│   ├── googlenet.py
│   ├── resnet.py
│   ├── convnexttinynet.py
│   └── costumnet.py
└── .gitignore
```

---

## Progress

- [x] Repository, team branches and Pull Request workflow set up
- [x] LeNet-5
- [x] AlexNet
- [x] GoogLeNet
- [x] ResNet-50
- [ ] ConvNeXt-Tiny
- [ ] Custom network
- [ ] `configs.py` — shared settings
- [ ] Data loading and preprocessing
- [ ] Training loop
- [ ] `metrics.py` — evaluation
- [ ] `main.py` — command-line entry point
- [ ] Train all models
- [ ] Results table and charts
- [ ] Final report

---

## Dataset

_To be finalised._ Images are resized on loading to the input size each model
expects (32×32 for LeNet-5, 224×224 for the others), so source images can be any
resolution. The dataset is kept out of git (see `.gitignore`).

---

## Results

_Coming after training._ Planned metrics for every model: accuracy, macro-F1,
per-class precision / recall, confusion matrix and parameter count.

---

## Getting started

```bash
git clone https://github.com/E-Zakirovich/deep-learning-group-project.git
cd deep-learning-group-project
pip install torch torchvision pillow
```

Training commands will be added once `main.py` is ready.

---

## Workflow

Each member works on their own branch and opens a **Pull Request into `main`**.

```bash
git checkout <your-branch>
git pull                      # get the latest
git merge main                # bring in everyone's merged work
# ...make changes...
git add <files>
git commit -m "feat: short description of the change"
git push
```

Commit messages follow a simple prefix style: `feat:` new code, `fix:` bug fix,
`docs:` documentation, `chore:` setup and housekeeping.
