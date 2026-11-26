# 🫘 Dry Bean Classifier

Classify seven varieties of dry bean from shape measurements taken from photos, and explore the data in a browser app.

The dataset has **13,611 beans** of 7 types (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira). Each bean is described by **16 measurements** of its outline, such as area, perimeter, axis lengths, roundness and four shape factors. The full description is in [`data/Dry_Bean_Dataset.txt`](data/Dry_Bean_Dataset.txt).

![Classify a bean](docs/classify.png)

## What's in this repo

| File | What it does |
|---|---|
| `app.py` | Streamlit web app: classify a bean, explore the data, see how well the model does |
| `train.py` | Trains the classifier used by the app and saves it to `models/` |
| `beans.ipynb` | The analysis notebook: exploration, PCA, feature importance, SVMs and a neural net |
| `beans_original.ipynb` | The original notebook, kept unchanged for comparison |
| `build_notebook.py` | Generates `beans.ipynb`, so the notebook is easy to edit and review as plain Python |
| `data/` | The dataset (CSV) and its description |

## Quick start

You need Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first time it starts, it trains the model (a few seconds) and saves it to `models/`. To retrain on purpose, run `python train.py`.

To run the notebook as well, install the extra packages. They include TensorFlow, which is a large download.

```bash
pip install -r requirements-notebook.txt
jupyter notebook beans.ipynb
```

## The app

It has three tabs.

- **Classify a bean.** Pick a bean type to start from a real bean in the dataset, then change any of its 16 measurements. The app shows the predicted type and the model's confidence for every type, updating as you edit. You can also upload a CSV of many beans and download the predictions. If the file has a `Class` column, the app reports the accuracy on it.
- **Explore the data.** Shows how many beans there are of each type, a scatter plot of any two measurements coloured by type, the average measurements per type and a correlation heatmap.
- **Model performance.** Shows test accuracy, precision and recall for each type, and a confusion matrix of which types get mixed up.

| Explore the data | Model performance |
|---|---|
| ![Explore](docs/explore.png) | ![Performance](docs/performance.png) |

### The model

The app uses a **linear support vector machine (SVM)** on all 16 measurements, after scaling each to the same range. It is trained on 75% of the beans and tested on the 25% it never saw, keeping the proportion of each type the same in both. It scores **92.8% test accuracy**. Most of its mistakes are Sira beans confused with Dermason, and Barbunya with Cali. Those pairs overlap a lot in shape.

The SVM's scores are calibrated into probabilities so the app can show a confidence for each type.

## The notebook

`beans.ipynb` walks through the analysis:

1. **Explore:** class counts, averages per type, summary statistics, a correlation heatmap and scatter plots with a linear fit.
2. **Principal component analysis (PCA):** compresses the 16 measurements to 3 components. These keep about 90% of the variance.
3. **Feature importance:** an ExtraTrees model ranks which measurements matter most.
4. **SVM, one-vs-rest vs one-vs-one:** compares the two ways of extending a two-class SVM to seven classes, with and without PCA.
5. **Neural network:** a small Keras network trained on all 16 measurements.

Results on the same held-out test set:

| Model | Test accuracy |
|---|---|
| Neural net, all 16 features | 93.9% |
| SVM one-vs-one, all 16 features | 93.6% |
| SVM one-vs-one, 3 PCA components | 88.9% |
| SVM one-vs-rest, 3 PCA components | 66.3% |

Compressing to 3 PCA components costs about 5 points of accuracy. With all features, a plain linear SVM nearly matches the neural network. One-vs-rest on 3 components does badly: it never predicts Sira at all, and gets Barbunya almost entirely wrong.

## What changed from the original notebook

The original was written a few years ago and no longer ran on current packages. It also had a few bugs.

### Updated for current packages
- Tested on Python 3.13 with pandas 3.1, NumPy 2.5, scikit-learn 1.9 and TensorFlow 2.21 / Keras 3.15.
- The Keras imports and model definition now use the Keras 3 style: `import keras`, with `keras.Input(...)` replacing the old `input_dim=` argument.
- `groupby(...).mean()` now passes `numeric_only=True`, which pandas wants stated explicitly.
- The CSV starts with a hidden byte-order mark, so it is read with `encoding='utf-8-sig'`. Otherwise the first column name can come out as `﻿Area`.
- The commented-out per-class count `print` lines are replaced by `value_counts()`.
- Removed an import that was never used (`make_classification`).
- In the app, `SVC(probability=True)` was deprecated in scikit-learn 1.9. It is replaced by the recommended `CalibratedClassifierCV`.

### Bugs fixed
- **The neural net never ran.** Its input layer expected 7 features while the data had 3. It was also never compiled or trained. It now has the right input size and is compiled and trained, with a learning curve and a classification report.
- **Test data leaked into training.** The scaler and PCA were fitted on the whole dataset before the train/test split, so the test set influenced training. Scaling and PCA now sit inside a scikit-learn `Pipeline` that is fitted on the training set only.
- **`NameError: name 'X_train' is not defined`.** Cells had been run out of order. The notebook now runs cleanly from top to bottom.
- **Feature importances changed every run.** `ExtraTreesClassifier` is random by design. It now gets a fixed `random_state`, and so does everything else that is random, so results repeat.

### Other improvements
- The train/test split is stratified, so every bean type keeps the same proportion in both sets.
- `classification_report` uses `zero_division=0`. It no longer warns when a model never predicts a class.
- Added a comparison with and without PCA, a confusion matrix and a summary table of every model's accuracy.
- Plots have axis labels and titles. The scatter plot fit line is drawn in sorted order.

## Dataset and credit

Koklu, M. and Ozkan, I. A. (2020). "Multiclass Classification of Dry Beans Using Computer Vision and Machine Learning Techniques." *Computers and Electronics in Agriculture*, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507

The dataset is from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).
