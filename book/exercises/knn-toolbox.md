# Programming exercise: the Pattern Recognition Toolbox

The programming exercises of the lecture use a small Python toolbox: every classifier is a class with two methods,
`fit(X, y)` (learning phase) and `predict(X)` (classification phase). The first classifier to implement is the
**k-nearest-neighbour** classifier. Explore it here first, then write it yourself.

## Learning phase and classification phase {#fit-predict}

- **fit(X, y):** `X` has one row per training sample (`shape = [m, d]`, here 6 samples with 2 features), `y` holds the
  class labels (`shape = [m]`). For k-NN, learning means storing the samples -- nothing else.
- **predict(X):** `X` now holds the samples to classify -- in the exercise GUI one row per pixel of the window
  (e.g. `shape = (769024, 2)`), so it is *not* the `X` of `fit`. The classifier returns one label per row; there is no ground
  truth.

## k nearest neighbours {#knn}

- \(k=1\): every point gets the class of its nearest training sample. The decision regions are the cells of a Voronoi
  diagram.
- \(k=3, 5, \dots\): majority vote among the \(k\) closest samples. Larger \(k\) smooths the boundary and ignores single
  outliers, at the price of blurring small structures.

<div class="pr-demo" data-demo="exercises/knn"></div>

**Try this:**

1. With the exercise data and \(k=1\), drag one sample and watch its Voronoi cell move with it.
2. Load the noisy blobs and increase \(k\) from 1 to 15. Watch the islands disappear and follow the leave-one-out error over \(k\) in the plot on the right (red rings: the samples
   the others misclassify).
3. Switch the distance to L1 or L∞: the boundaries become axis-parallel or diagonal pieces -- the norm decides what "near"
   means (see [chapter 08, Norms](../chapters/08_norms.md)).

## Your implementation

```python
import numpy as np

class kNearestNeighbor:
    def __init__(self, k=1):
        self.k = k

    def fit(self, X, y):
        # learning phase: store the training samples X (m x d) and labels y (m,)
        ...

    def predict(self, X):
        # classification phase: for every row of X (n x d) find the k closest training samples
        # and return the majority label, shape (n,)
        ...
        return y
```

Test your class with the six samples of the exercise before you start the GUI -- classifying every pixel is slow if
`predict` loops over the pixels in Python. Compute all distances at once with NumPy broadcasting instead.

```python
X = np.array([[-1.66, 0.73], [-0.75, 1.21], [-1.36, -0.85], [0.67, -0.43], [0.93, 1.0], [1.91, 3.05]])
y = np.array([0, 0, 2, 2, 5, 5])
```

??? question "Why use \(k > 1\)?"
    With \(k=1\) a single mislabelled or noisy sample owns a whole region. A majority vote of several neighbours ignores
    such outliers and gives smoother, more reliable decision boundaries.

??? question "What does fitting cost, what does prediction cost?"
    Fitting is free (store the data). Prediction has to compare every query with all \(m\) training samples, \(O(m\,d)\) per
    query -- k-NN moves the work from training to classification.
