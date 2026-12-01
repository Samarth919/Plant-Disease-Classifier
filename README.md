# Plant Disease Classifier

Upload a leaf photo, pick the crop, get the disease. One CNN per crop, trained on the PlantVillage dataset, served by FastAPI with a React frontend.

| Crop | Classes | Test accuracy |
|---|---|---|
| Potato | Early Blight, Late Blight, Healthy | 96.1% |
| Bell Pepper | Bacterial Spot, Healthy | 100% |
| Tomato | 9 diseases + Healthy | 94.6% |
| Crop check | Potato, Bell Pepper, Tomato | 98.5% |

Before predicting the disease, a crop-check model identifies which crop the leaf is. If it doesn't match the crop you picked, the app says so ("This looks like a Potato leaf, not Tomato") and offers to switch, instead of giving a confident wrong disease.

Test accuracy is measured on a held-out 10% of images that the model never saw during training. Per-class numbers are in `models/metadata.json`.

## Project layout

```
DL/
├── Datasets/
│   ├── PlantVillage.zip          original download
│   └── PlantVillage/
│       ├── Potato/               3 class folders
│       ├── Pepper_Bell/          2 class folders
│       └── Tomato/               10 class folders
└── Plant_Disease/
    ├── backend/main.py           FastAPI server (/predict, /plants, /test)
    ├── frontend/                 React + Tailwind app
    ├── models/                   trained .keras models + metadata.json
    ├── notebooks/                exploration notebook per crop
    ├── train_models.py           trains all models
    └── requirements.txt
```

## Run the app

```bash
pip install -r requirements.txt
python backend/main.py            # http://127.0.0.1:8000

cd frontend
npm install
npm start                         # http://localhost:3000
```

## Retrain the models

Training uses Keras on the PyTorch backend so it runs on an NVIDIA GPU on Windows. TensorFlow dropped native-Windows GPU support after 2.10. The saved `.keras` files still load in TensorFlow for the backend.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python train_models.py            # everything
python train_models.py tomato     # one disease model
python train_models.py crop       # crop-check model only
```

- Split: 80% train, 10% validation, 10% test. The split is fixed once, by file, with seed 42.
- Up to 30 epochs. Training stops early when validation loss stops improving, and the learning rate is halved when it plateaus.
- Class weights balance rare classes, such as Potato Healthy with 152 images.
- On an RTX 3050 Ti Laptop GPU, training takes about 5 minutes for potato, about 35 minutes for tomato and about 40 minutes for the crop check.
