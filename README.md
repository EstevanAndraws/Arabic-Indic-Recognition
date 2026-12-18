# Arabic-Indic Handwritten Number Recognition (٠١٢٣٤٥٦٧٨٩)

Reads a handwritten multi-digit Arabic-Indic number from a photo, compares a **Custom CNN** with a
**fine-tuned ResNet18**, and serves it in a **Streamlit** app (upload or camera).

## Pipeline
```
photo -> gray -> polarity + shadow removal -> Otsu -> connected components (cv2) -> filter noise
      -> merge broken strokes -> sort LEFT->RIGHT -> crop each digit -> centre 28x28 (same as training)
      -> CNN / ResNet18 / ensemble -> concatenate digits -> final number
```
Arabic-Indic numbers are read left-to-right.

## Data (Phase 1)
* **MADBase** (Arabic handwritten digits, 60 000 train / 10 000 test, 28x28) - HuggingFace `MagedSaeed/MADBase`.
* **Own samples** - 330 digits (33 per class) collected from volunteers, cropped and labelled (`data/own/digits_own/<digit>/`).
* Every image (MADBase, own, and crops at inference time) goes through the **same** `normalize_digit()`
  in `src/preprocess.py` (grayscale, polarity detection, illumination flattening, Otsu, noise removal,
  crop, 20x20 resize, centre-of-mass centring in 28x28).
* Splits: MADBase train -> 90 % train / 10 % val; MADBase test untouched. Own digits -> a whole
  session/writer group (`digit_<d>_<sessionid>_NN.png`) is held out as **own test**; the rest is split 75/25
  into train/val. Own training digits are oversampled x6.

## Models (Phases 2-3)
| | Custom CNN | ResNet18 transfer |
|---|---|---|
| Input | 28x28 gray | same 28x28 (resized to 96x96 + ImageNet norm *inside* the model) |
| Design | 3 x (Conv-BN-ReLU x2, MaxPool), FC 256 | ImageNet weights, new 10-class head, **all layers fine-tuned** (backbone frozen for epoch 1) |
| Training | AdamW, OneCycle, label smoothing 0.1, GPU augmentation (rotation, shear, scale, shift, stroke thickness, blur, gamma, noise), AMP | same, backbone LR = head LR / 3 |

The two models receive identical inputs, so the same segmentation code is used for both (fair comparison).
An **ensemble** (mean of both softmax outputs) is reported as a bonus.

## Install
```bash
pip install -r requirements.txt
```

## Reproduce (Colab / local GPU)
Expected layout (same as the notebook):
```
<ROOT>/data/external/MADBase/{train,test}/{0..9}/*.png
<ROOT>/data/own/digits_own/{0..9}/*.png
```
```bash
python src/train.py --root <ROOT> --model cnn      --epochs 40
python src/train.py --root <ROOT> --model resnet18 --epochs 15
python src/evaluate.py --root <ROOT>
```
Weights go to `<ROOT>/weights/`, tables and figures to `<ROOT>/results/`
(`model_comparison.csv`, `number_level_results.csv`, `confusion_matrices.png`, `training_curves.png`, `robustness.png`).

## Run the app (Phase 4, option A)
```bash
WEIGHTS_DIR=<ROOT>/weights streamlit run app/app.py
```
Choose the model in the sidebar, upload an image or use the camera tab. The app shows the processed
binary image, the detected boxes, every 28x28 crop with its confidence, and the final number.

CLI: `python src/pipeline.py photo.jpg --weights <ROOT>/weights --model ensemble`

## Tests
`python tests/test_segmentation.py` - renders synthetic Arabic-Indic numbers (tilt, noise, blur, shadow) and checks the digit count.

## Tips for the best accuracy on your own photos
* Dark pen on plain white paper, good light, digits separated by a visible gap, one line of digits.
* The Arabic zero `٠` is a dot; write it big enough (not a speck) or lower *Min blob area* in the app.
* Add more of your own digits (different people) to `data/own/digits_own/` and retrain - this is the biggest gain for real photos.

## Results
Fill in from `results/model_comparison.csv` and `results/number_level_results.csv` after running `evaluate.py`.

## Sources
MADBase (El-Sherif & Abdelazeem, 2007) via HuggingFace `MagedSaeed/MADBase`; ResNet18 ImageNet weights from torchvision.
