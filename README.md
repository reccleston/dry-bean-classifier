# 🫘 Dry Bean Classifier

Classify seven varieties of dry bean from shape measurements taken from photos, and explore the data in a browser app.

The dataset has **13,611 beans** of 7 types (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira). Each bean is described by **16 measurements** of its outline, such as area, perimeter, axis lengths, roundness and four shape factors. The full description is in [`data/Dry_Bean_Dataset.txt`](data/Dry_Bean_Dataset.txt).

![Classify a bean](docs/classify.png)

## What's in this repo

| File | What it does |
|---|---|
| `app.py` | Streamlit web app: classify a bean, explore the data, see how well the model does |
| `bean_image.py` | Draws the pixel-art picture of a bean from its measurements |
| `drawing.py` | The drawing pad, and the code that measures a drawn shape the same way as the real beans |
| `features.py` | Plain-language descriptions and formulas for the 16 measurements |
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

It has five tabs.

- **Classify a bean.** Choose a bean type. The app loads the 16 measurements of a real bean of that type, picked at random from the beans the model was **never trained on**, or the average bean of that type. The model sees only the numbers, not the type you chose, and guesses which type it is.
  - **The result** shows the model's guess and whether it was right.
  - **The bar chart** shows the model's confidence in each of the 7 types. They add up to 100%, and the true type is highlighted.
  - **A pixel-art picture** of the bean is drawn from its length, width and Solidity, which sets the depth of the dent in its side. Every bean is drawn at the same scale, and the average bean of each type is shown beside it for comparison. The picture is for people only. The model never sees it, just the 16 numbers.
  - **Editing any measurement** turns it into a hypothetical bean, and the prediction updates as you type. Many measurements are calculated from each other, so changing related ones together, such as AspectRation, Eccentricity and Compactness, has more effect than changing one.
  - **Hovering** over the **?** next to a measurement explains it.
  - **A CSV of many beans** can also be uploaded, and the predictions downloaded.
- **Draw a bean.** Draw a shape on a pixel grid, and the model says which type it's most like.
  - **The grid** uses the same scale as the bean pictures: each square is 12×12 pixels of the original photos, so size matters.
  - **Drawing tools:** draw, erase, three brush sizes and clear. You can draw a filled shape or just an outline; outlines are filled in for you.
  - **Guides:** faint dots can show the size and shape of any type's average bean, or you can load that shape to start from and edit it.
  - **How it's measured:** the drawing is scaled up to photo pixels and smoothed, then measured with scikit-image's `regionprops`, which uses the same definitions as the dataset. Thin stray strokes and nubs are trimmed first, because even a few stray squares change Solidity enough to change the answer.
  - **Limits:** drawings sit straight on the grid, while the photographed beans lay at random angles, so Extent comes out a bit higher than for real beans, and roundness a bit lower. Of the 7 average bean shapes drawn on the grid, the model recognises 6. Cali comes out as Barbunya, a pair it also mixes up on real beans.
- **Explore the data.** Shows how many beans there are of each type, a scatter plot of any two measurements coloured by type, the average measurements per type and a correlation heatmap.
- **Model performance.** Shows test accuracy, precision and recall for each type, and a confusion matrix of which types get mixed up.
- **What the measurements mean.** A plain-language guide to all 16 measurements, with their formulas.

| A bean, its picture and the model's guess | Drawing a bean |
|---|---|
| ![Result](docs/result.png) | ![Draw](docs/draw.png) |

![Explore the data](docs/explore.png)

### The model

The app uses a **linear support vector machine (SVM)** on all 16 measurements, after scaling each to the same range. It is trained on 75% of the beans and tested on the 25% it never saw, keeping the proportion of each type the same in both. It scores **92.8% test accuracy**. Most of its mistakes are Sira beans confused with Dermason, and Barbunya with Cali. Those pairs overlap a lot in shape.

The SVM's scores are calibrated into probabilities so the app can show a confidence for each type.

## The 16 measurements

Each bean was photographed on its own and its outline traced, so lengths are in pixels and areas in pixels². A = Area, P = Perimeter, L = MajorAxisLength, l = MinorAxisLength.

| Measurement | What it means | Details |
|---|---|---|
| Area | How big the bean looks in the photo. | The number of pixels inside the bean's outline (A). |
| Perimeter | The length of the bean's outline. | The distance all the way around the bean's edge (P). Bumpy or long beans have a bigger perimeter for their size. |
| MajorAxisLength | How long the bean is. | The length of the longest line that fits across the bean (L). |
| MinorAxisLength | How wide the bean is. | The longest line across the bean at right angles to its length (l). |
| ConvexArea | The area if the outline were stretched tight like a rubber band. | Pixels inside the smallest convex shape that contains the bean. It fills in any dents, so it is always at least as big as Area. |
| EquivDiameter | The diameter of a circle with the same area as the bean. | √(4A/π). A single number for overall size that ignores shape. |
| AspectRation | Length divided by width. 1 = as wide as long; bigger = longer and thinner. | L / l. (The column name is misspelled in the original dataset.) |
| Eccentricity | How stretched the bean is, from 0 (a circle) to nearly 1 (a long oval). | The eccentricity of the ellipse with the same spread as the bean. It tells a similar story to AspectRation. |
| Extent | How much of its bounding rectangle the bean fills. | Area ÷ the area of the smallest upright rectangle around the bean. Lower values mean a more irregular or tilted shape. |
| Solidity | How free of dents the outline is. 1 = no dents at all. | Area / ConvexArea. Also called convexity. Almost every bean is above 0.97, so small differences matter. |
| roundness | How close the outline is to a circle. 1 = a perfect circle. | 4πA / P². Smooth, round beans score high; long or bumpy ones lower. |
| Compactness | How round the bean is, judged by its length. 1 = a circle. | EquivDiameter / L: the width of a same-area circle divided by the bean's length. |
| ShapeFactor1 | Length relative to area. Higher for small, elongated beans. | L / A. |
| ShapeFactor2 | Area relative to length cubed. Higher for small, round beans. | A / L³. |
| ShapeFactor3 | Area compared with a circle as wide as the bean is long. 1 = a circle. | 4A / (πL²), which equals Compactness². |
| ShapeFactor4 | How closely the bean matches a perfect ellipse of its length and width. 1 = exact. | A / (π · L/2 · l/2). Almost every bean is above 0.98. |

The dataset's own description gets Extent and Solidity backwards: the real values are bean area divided by the box and hull areas, as listed here. The four ShapeFactors aren't defined in the dataset, so their formulas were worked out from the values themselves. All formulas match the data to rounding error.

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
