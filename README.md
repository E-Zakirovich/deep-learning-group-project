# Deep Learning Group Project — Image Classification with CNNs

A comparison of classic and modern convolutional neural networks on the same
image-classification task, implemented in **PyTorch**. Every model is trained and
evaluated on identical data with the same pipeline, so the results can be compared
fairly.

> 🚧 **Status: in progress.** The data pipeline and training script are
> ready; full training and evaluation come next. See [Progress](#progress).

---

## Team

| Member | GitHub | Branch | Responsibility |
|---|---|---|---|
| Laylo | [@Laylo123](https://github.com/Laylo123) | `laylo` | LeNet-5, AlexNet |
| Gulyuz | [@IGulyuz](https://github.com/IGulyuz) | `igulyuz` | GoogLeNet |
| Samira | [@samirakhon1112](https://github.com/samirakhon1112) | `samira` | ResNet-50 |
| Nozimjon | [@Nozimjon007](https://github.com/Nozimjon007) | `nozimjon` | ConvNeXt-Tiny, data pipeline, training script |
| Azamat | [@E-Zakirovich](https://github.com/E-Zakirovich) | `zakirovich` | _TBD_ |

---

## Models

| Model | Year | File | Input | Key idea | Status |
|---|---:|---|---|---|:---:|
| LeNet-5 | 1998 | `models/lenet.py` | 32×32 | First practical CNN: conv → pool → fully connected | ✅ |
| AlexNet | 2012 | `models/alexnet.py` | 224×224 | Deep CNN with ReLU and dropout | ✅ |
| GoogLeNet | 2014 | `models/googlenet.py` | 224×224 | Inception blocks: parallel 1×1 / 3×3 / 5×5 convolutions | ✅ |
| ResNet-50 | 2015 | `models/resnet.py` | 224×224 | Residual (skip) connections with bottleneck blocks | ✅ |
| ConvNeXt-Tiny | 2022 | `models/convnexttinynet.py` | 224×224 | Modernised CNN design, ImageNet-pretrained | ✅ |
| Custom net | — | `models/costumnet.py` | _TBD_ | Our own architecture | ⏳ |

---

## Project structure

```
.
├── main.py            # entry point: train / evaluate a chosen model   (planned)
├── train.py           # trains one model chosen by name
├── configs.py         # shared settings: image size, lr, batch size
├── metrics.py         # accuracy, precision / recall / F1, confusion    (planned)
├── data_pipeline/
│   ├── decode.py      # reads the .mat files
│   ├── split.py       # train / val / test split by patient
│   ├── preprocess.py  # saves the images to dataset/
│   └── dataset.py     # PyTorch Dataset and DataLoader
├── models/
│   ├── lenet.py
│   ├── alexnet.py
│   ├── googlenet.py
│   ├── resnet.py
│   ├── convnexttinynet.py
│   └── costumnet.py
├── requirements.txt
└── .gitignore
```

---

## Progress

- [x] Repository, team branches and Pull Request workflow set up
- [x] LeNet-5
- [x] AlexNet
- [x] GoogLeNet
- [x] ResNet-50
- [x] ConvNeXt-Tiny
- [ ] Custom network
- [x] `configs.py` — shared settings
- [x] Data loading and preprocessing
- [x] Training loop
- [ ] `metrics.py` — evaluation
- [ ] `main.py` — command-line entry point
- [ ] Train all models
- [ ] Results table and charts
- [ ] Final report

---

## Dataset

[Brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
by Jun Cheng: 3064 grayscale MRI slices from 233 patients, stored as `.mat` files.

| Split | Patient IDs | Images | Glioma | Meningioma | Pituitary |
|---|---:|---:|---:|---:|---:|
| train | 166 | 2121 | 987 | 488 | 646 |
| val | 32 | 425 | 192 | 99 | 134 |
| test | 35 | 518 | 247 | 121 | 150 |

The split is made by patient, so no patient appears in two splits. Images are
resized on loading to the input size each model expects (32×32 for LeNet-5,
224×224 for the others). The dataset is kept out of git (see `.gitignore`).

---

## Results

_Coming after training._ Planned metrics for every model: accuracy, macro-F1,
per-class precision / recall, confusion matrix and parameter count.

---

## Getting started

```bash
git clone https://github.com/E-Zakirovich/deep-learning-group-project.git
cd deep-learning-group-project
pip install -r requirements.txt
```

Download the four `.zip` files from the dataset page, unzip them into one folder
outside the repository, and create the images (only once):

```bash
python -m data_pipeline.preprocess --mat-dir path/to/mat/files
```

Train a model (`lenet`, `alexnet`, `googlenet`, `resnet` or `convnext`):

```bash
python train.py --model lenet
python train.py --model resnet --limit 64 --epochs 1   # quick test
```

If the computer runs out of memory, add a smaller batch, for example `--batch-size 8`.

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
