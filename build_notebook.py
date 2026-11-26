"""Builds beans.ipynb from the cells below (keeps the notebook easy to diff/edit)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Dry Bean Classification

13,611 beans, 16 shape features, 7 classes (Koklu & Ozkan, 2020). See `data/Dry_Bean_Dataset.txt`.
""")

code("""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide TensorFlow startup logs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import keras
from keras import layers

SEED = 1
keras.utils.set_random_seed(SEED)
%matplotlib inline
""")

md("## Load and explore")

code("""
# utf-8-sig strips the byte-order mark at the start of the CSV
beans = pd.read_csv('data/Dry_Bean_Dataset.csv', encoding='utf-8-sig')
beans
""")

code("""
bean_types = beans.groupby('Class').mean(numeric_only=True)
bean_types
""")

code("""
# number of beans per class (the dataset is imbalanced)
beans['Class'].value_counts()
""")

code("beans.describe()")

code("""
corr = beans.drop(columns='Class').corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap='coolwarm', center=0)
plt.title('Feature correlation')
plt.show()
""")

code("""
def make_scatter(df, x_col, y_col, label_points=True):
    x, y = df[x_col], df[y_col]
    plt.scatter(x, y)

    # linear fit
    m, b = np.polyfit(x, y, 1)
    xs = np.sort(x.to_numpy())
    plt.plot(xs, m * xs + b, color='green')

    if label_points:
        for idx, row in df.iterrows():
            plt.text(row[x_col], row[y_col], idx)

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.show()
    print(f'slope of line {m}')
""")

code("make_scatter(bean_types, 'MajorAxisLength', 'MinorAxisLength')")
code("make_scatter(bean_types, 'Area', 'Compactness')")

code("""
sira_beans = beans[beans['Class'] == 'SIRA']
horoz_beans = beans[beans['Class'] == 'HOROZ']
dermason_beans = beans[beans['Class'] == 'DERMASON']

make_scatter(sira_beans.sample(200, random_state=SEED), 'Area', 'Compactness', label_points=False)
""")

md("""
## Bean classification

Split **first**, then scale and reduce. Fitting the scaler and PCA on the whole dataset before
splitting lets information from the test set leak into training.
""")

code("""
labels = {'SEKER': 0, 'DERMASON': 1, 'SIRA': 2, 'BARBUNYA': 3,
          'CALI': 4, 'HOROZ': 5, 'BOMBAY': 6}
names = list(labels)  # index order matches the integer labels

X = beans.drop(columns='Class')
y = beans['Class'].map(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=SEED, stratify=y)
""")

md("### PCA")

code("""
N_COMPONENTS = 3

scaler = StandardScaler().fit(X_train)
pca = PCA(n_components=N_COMPONENTS).fit(scaler.transform(X_train))

# share of the variance captured by each principal component
print(pca.explained_variance_ratio_)
""")

code("""
# loadings: how much each feature contributes to each component
loadings = pd.DataFrame(np.abs(pca.components_), columns=X.columns,
                        index=[f'PC{i+1}' for i in range(N_COMPONENTS)])
loadings.T.sort_values('PC1', ascending=False)
""")

md("""
### Feature importance

The importances used to change on every run because `ExtraTreesClassifier` is random
(random splits and feature subsets). Setting `random_state` makes it repeatable.
""")

code("""
trees = ExtraTreesClassifier(random_state=SEED).fit(X_train, y_train)
feat_importances = pd.Series(trees.feature_importances_, index=X.columns)
feat_importances.nlargest(10).sort_values().plot(kind='barh')
plt.title('Top 10 features (ExtraTrees)')
plt.show()
""")

md("### SVM: one-vs-rest vs one-vs-one")

code("""
def svm_pipeline(strategy, n_components=N_COMPONENTS):
    steps = [StandardScaler()]
    if n_components:
        steps.append(PCA(n_components=n_components))
    steps.append(strategy(SVC(kernel='linear')))
    return make_pipeline(*steps)

results = {}

def evaluate(name, model):
    model.fit(X_train, y_train)
    yhat = model.predict(X_test)
    results[name] = (yhat == y_test).mean()
    print(name, '\\n')
    print(classification_report(y_test, yhat, target_names=names, zero_division=0))
    return yhat
""")

code("yhat_ovr = evaluate('OVR, 3 PCs', svm_pipeline(OneVsRestClassifier))")
code("yhat_ovo = evaluate('OVO, 3 PCs', svm_pipeline(OneVsOneClassifier))")
code("""
# same as above but on all 16 scaled features, no PCA
yhat_ovo_full = evaluate('OVO, all features', svm_pipeline(OneVsOneClassifier, n_components=None))
""")

code("""
ConfusionMatrixDisplay.from_predictions(y_test, yhat_ovo_full, display_labels=names,
                                        xticks_rotation=45, cmap='Blues')
plt.show()
""")

md("### Neural network")

code("""
nn_scaler = StandardScaler().fit(X_train)
Xs_train, Xs_test = nn_scaler.transform(X_train), nn_scaler.transform(X_test)

deep_model = keras.Sequential([
    keras.Input(shape=(X.shape[1],)),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(len(labels), activation='softmax'),
])
deep_model.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])
deep_model.summary()
""")

code("""
history = deep_model.fit(Xs_train, y_train, validation_split=0.2,
                         epochs=50, batch_size=64, verbose=0)

pd.DataFrame(history.history)[['accuracy', 'val_accuracy']].plot()
plt.xlabel('epoch')
plt.show()
""")

code("""
yhat_nn = deep_model.predict(Xs_test, verbose=0).argmax(axis=1)
results['Neural net'] = (yhat_nn == y_test).mean()
print(classification_report(y_test, yhat_nn, target_names=names))
""")

code("""
pd.Series(results, name='test accuracy').sort_values(ascending=False).to_frame()
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'beans.ipynb')
print('wrote beans.ipynb')
