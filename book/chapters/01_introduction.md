# 01 · Introduction

<div class="slide-links" markdown>
[Slides (PDF)](../slides/01_introduction.pdf){ .btn } [Slides (PowerPoint)](../slides/01_introduction.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - A pattern recognition system maps a signal to a feature vector \(\boldsymbol c\in\mathbb R^d\) and the feature vector to a
      class; this lecture is about the last two blocks: **classification and training**.
    - Two features that each overlap strongly can separate the classes well *jointly*; where the classes overlap, even the
      best rule and infinitely many samples leave an error floor.
    - A flexible boundary that explains every training sample is not the goal -- what counts is the error on **new** data.
    - Classifiers are evaluated with the confusion matrix: recognition rate, UAR, recall, precision, F-measure, and -- for
      a threshold decision -- the ROC curve and the AUC.

## Pattern recognition in Erlangen {#history}

The lecture comes from more than 50 years of pattern recognition at the Pattern Recognition Lab in Erlangen, founded by
Heinrich Niemann in 1975, shaped by Joachim Hornegger and Stefan Steidl, with applications on many sensors: CT, cameras,
microphones, wearables. The open-access book *50 Years of Pattern Recognition* tells the story -- the classical methods of
this lecture are the foundation that these applications were built on.

*Slides: Pattern Recognition in Erlangen, Geek Break "Where does all this come from?"*

## The classification pipeline {#pipeline}

A classic pattern recognition system is a chain of blocks. **Recording** turns the sensor signal into a digital signal
\(\boldsymbol f\). **Preprocessing** stays in the signal domain (image in, image out; here a smoothed signal \(\boldsymbol h\)).
**Feature extraction** maps the signal to a few numbers, the feature vector \(\boldsymbol c\in\mathbb R^d\). The
**classifier** maps \(\boldsymbol c\) to a class \(\Omega_\kappa\); it was set up in a **learning phase** from a set
\(\omega\) of training samples. The introductory course covers the first blocks; this lecture starts from a given
\(\boldsymbol c\) and asks how to classify and train. Deep networks learn preprocessing and features end to end, but their
architecture still mirrors these blocks.

<div class="pr-demo" data-demo="01_introduction/pipeline"></div>

**Try this:**

1. Record a few patterns of both classes: the black cross lands near the cloud of its class in feature space, and the bar of the nearer class mean decides.
2. Set the smoothing window to 1 and raise the noise: the zero-crossing count (feature \(c_1\)) explodes, the training
   clouds smear out and errors appear (bottom left: training errors for every window). Then smooth again --
   preprocessing rescues the features.
3. The amplitude \(c_2\) does not help to separate the classes: not every feature carries class information.

*Slides: Lecture Topics, The Pipeline Today, Lecture Topics -- How They Connect, Pattern Recognition -- What For?*

## The Iris example: one feature or two? {#iris-features}

The running example: sort Iris flowers by species with a camera. Candidate features are the length and width of the
sepals (the outer, leaf-like parts) and petals (the inner, colored leaves). Sepal length alone is a **poor feature**: the
histograms of *versicolor* and *virginica* overlap, and every threshold puts many flowers into the wrong bucket. *Where*
to put the threshold depends on the **costs**: if orange flowers in the blue bucket are worse, move the threshold to the
left. Combining two features into the feature vector \(\boldsymbol x^T = [x_1, x_2]\) separates the species much better
with a straight line -- still not perfectly.

<div class="pr-demo" data-demo="01_introduction/iris-features"></div>

**Try this:**

1. With sepal length as \(x_1\), move \(\theta\): count the errors on both sides. Choose sepal width as \(x_1\) to see the
   second histogram of the slides.
2. Set the cost of a mistake left of \(\theta\) to 5 and press *Best θ*: the threshold moves left -- more flowers go to the
   orange bucket.
3. Choose petal length and petal width: the species almost separate. Feature choice matters more than the classifier.
4. Watch the bar chart *flowers wrong* while you switch the features: it answers the question of this section -- two
   features beat either one alone, but by how much depends on the pair.

*Slides: Example, Example (cont.) (problem analysis, preprocessing, sepal length, sepal width, \(\boldsymbol x^T = [x_1,x_2]\))*

## Why a second feature helps {#second-feature}

Each histogram is a **projection** of the 2-D scatter plot: summing up the columns gives back the distribution of \(x_1\)
alone. Two elongated, correlated clusters can overlap strongly in *each* projection and still be separated well by a line
in 2-D. With class means \(\mp(0.5,-0.5)\) and covariance \(\begin{pmatrix}1&\rho\\ \rho&1\end{pmatrix}\), one feature errs
in \(\Phi(-0.5)=30.9\,\%\) of the cases, both features together only in \(\Phi(-\Delta/2)\) with
\(\Delta^2 = 2/(1-\rho)\) (\(\Phi\): area under the standard normal curve). The distance to the boundary hints at how sure a
decision is, but it is only a surrogate for confidence -- calibrated posteriors come in chapter 02.

<div class="pr-demo" data-demo="01_introduction/second-feature"></div>

**Try this:** move \(\rho\) from 0.9 down to 0: the marginals do not change at all, but the joint error grows from about
1 % to 24 %. At negative \(\rho\) the second feature hardly helps.

*Slides: Why a Second Feature Helps*

## Overfitting and generalization {#overfitting}

More features can help, but uncorrelated "noisy features" can also hurt. A flexible boundary can classify **every
training sample** correctly -- with holes and islands around single flowers. It explains the training samples, not the
class distributions behind them. The goal of a classifier is to classify **novel** input correctly: generalization.
Therefore performance is always measured on data that was *not* used for training. A k-nearest-neighbour classifier shows
the effect: \(k=1\) is the most flexible boundary.

<div class="pr-demo" data-demo="01_introduction/overfitting"></div>

**Try this:**

1. At \(k=1\) the training error is (almost) zero, the test error is not. Increase \(k\): the islands disappear, the
   training error rises and the test error first drops.
2. Press *New random split* a few times: the best \(k\) changes -- a single test set is a noisy measurement.

*Slides: Example (cont.) (flexible boundary, generalization)*

## More data or more features? {#error-floor}

Where both class densities are high, the *same* \(x\) comes from both classes, so every decision for this \(x\) is wrong
for some samples. Even the best rule errs with probability = area under the **lower** curve: the **Bayes error**
(chapter 02). For \(\mathcal N(x;-0.5,1)\) vs. \(\mathcal N(x;0.5,1)\) with equal priors that is \(30.9\,\%\). A rule
learned from \(m\) samples (estimate the class means, decide for the closer one) improves with \(m\) -- but only down to
this floor. A second, independent feature lowers the floor to \(24.0\,\%\): new information, not more of the same. If
experts cannot tell the classes apart, the information may not be in the data -- then you need a new feature or sensor.

<div class="pr-demo" data-demo="01_introduction/more-data"></div>

**Try this:**

1. At \(m=2\) press *New training set* several times: the learned boundary jumps around. At \(m=1000\) it sits at 0.
2. Switch to two features: the whole curve moves down, and no amount of data reaches it with one feature.

*Slides: Geek Break "More data? (1/2) Overlap sets an error floor", "More data? (2/2) Data reaches the floor, features lower it"*

## One recipe, many classifiers {#recipe}

A classifier is defined by a few ingredients: a **model of the decision boundary**, a **loss or norm**, and an
**optimization** method. Logistic regression (linear, log-likelihood, convex, Newton), the perceptron (linear, distances
of misclassified samples, iterative updates), the SVM (linear in a kernel feature space, hinge loss plus norm of
\(\boldsymbol\alpha\), quadratic program), AdaBoost (weighted sum of weak classifiers, exponential loss, greedy) and neural
networks (nested nonlinear functions, e.g. cross-entropy, gradient descent) are different choices of the same three
ingredients. Sensor, data, model and evaluation are also a checklist for claims you read online: is it physically
plausible for this sensor, are model, data and evaluation available, has anyone reproduced it?

*Slides: One Recipe, Many Classifiers, Geek Break "Can Wi-Fi see your body pose through the wall?"*

## From signal to features: sampling and quantization {#sampling}

The steps before the classifier: collect representative data -- and labels for supervised learning; record the signal
(camera, microphone, x-ray, ...); **digitize** it; preprocess; compute features. Digitization has two parts.
**Sampling** keeps the signal value every \(T = 1/f_s\) seconds; the samples determine the signal only if \(f_s\) is larger
than twice its highest frequency (Nyquist), otherwise **aliasing** makes it look like a slower signal. **Quantization**
rounds each value to one of \(2^b\) levels; the rounding error has a standard deviation of about \(\Delta/\sqrt{12}\) for a
level height \(\Delta\).

<div class="pr-demo" data-demo="01_introduction/sampling"></div>

**Try this:**

1. Lower \(f_s\) below 10 Hz: the orange reconstruction no longer follows the gray signal -- aliasing.
2. Set \(b=1\) and \(b=8\): with 2 levels the signal is barely recognizable, with 256 levels the error is invisible.

*Slides: The Pipeline Today, Feature Extraction*

## Postulates of pattern recognition {#postulates}

The six postulates state when building a classifier makes sense at all -- no need to recite them, but understand them:

1. A **representative sample** \(\omega = \{{}^1\boldsymbol f(\boldsymbol x), \dots, {}^N\boldsymbol f(\boldsymbol x)\}\subseteq\Omega\)
   of patterns of the problem domain is available.
2. A simple pattern has **features** that characterize its membership in a class \(\Omega_\kappa\).
3. Features of the same class form a **compact** domain, different classes are reasonably separable: small intra-class,
   large inter-class distance (the Iris and second-feature demos above show more and less compact cases).
4. A complex pattern consists of **simpler constituents** with relations between them.
5. A complex pattern has a **structure**: not every arrangement of constituents is valid (a musical note in a circuit
   diagram is not).
6. Two patterns are **similar** if their features or constituents differ only slightly.

Without a representative labeled sample, or with only noise instead of features, no classifier can be built. The
properties "same class close, different classes far apart" can be written down mathematically and used to construct
feature spaces -- e.g. discriminant analysis (chapters 06/07).

*Slides: Postulates for Pattern Recognition, Postulates for Pattern Recognition (cont.)*

## Performance evaluation: the confusion matrix {#confusion-matrix}

The **confusion matrix** counts \(n_{ij}\), the samples of true class \(\Omega_i\) (row, reference) classified as
\(\Omega_j\) (column, hypothesis); the diagonal holds the correct decisions, row sums are \(N_\kappa\). From it:

\[
\mathsf{RR} = \frac1N\sum_\kappa n_{\kappa\kappa},\qquad
\mathsf{recall}_\kappa = \frac{n_{\kappa\kappa}}{N_\kappa},\qquad
\mathsf{precision}_\kappa = \frac{n_{\kappa\kappa}}{\sum_i n_{i\kappa}},\qquad
\mathsf{UAR} = \frac1K\sum_\kappa \frac{n_{\kappa\kappa}}{N_\kappa}.
\]

For two classes the cells are TP, FN, FP, TN. Recall (sensitivity) and specificity normalize by a **row** (the truth),
precision by a **column** (the decision) -- only the column mixes both classes, so only precision depends on how rare the
positive class is. Worked example: 1000 patients, 10 ill. Classifier A always says "healthy": RR = 99 %, but UAR = 50 %.
Classifier B finds 8 of the 10 ill with 50 false alarms: RR = 94.8 %, UAR = 87.5 %, but precision only 8/58 = 0.14.

<div class="pr-demo" data-demo="01_introduction/confusion"></div>

**Try this:**

1. Press *A* and *B*: the recognition rate prefers the useless classifier A, the UAR prefers B.
2. Highlight *precision* and raise the number of ill patients from 10 to 500 with recall and false alarm rate fixed:
   recall and specificity stay, precision climbs.
3. Press *"everyone is ill"*: recall 1, but precision 0.01 -- and look at the arithmetic mean of the two.

*Slides: Performance Evaluation, Performance Evaluation (cont.) (measures, worked example, two classes), Which Cells Over Which Cells?*

## F-measure: why the harmonic mean {#f-measure}

The F-measure combines recall \(r\) and precision \(p\) by their **harmonic** mean:
\(F = \frac{2rp}{r+p} = \frac{2\,\mathsf{TP}}{2\,\mathsf{TP}+\mathsf{FP}+\mathsf{FN}}\). The arithmetic mean would rank the
trivial rule "everyone is ill" (\(r=1, p=0.01\): 0.505) above classifier B (0.469). The harmonic mean inverts, averages,
and inverts back, so a small value dominates: \(\min\le F\le\sqrt{rp}\le\frac{r+p}2\le\max\) -- a "soft minimum". The true
negatives do not appear at all; in segmentation \(F = \frac{2|R\cap S|}{|R|+|S|}\) is the **Dice coefficient**.

<div class="pr-demo" data-demo="01_introduction/fmeasure"></div>

**Try this:** move the point along the dashed line \((r+p)/2 = 0.5\) from the middle to the corner \((1, 0)\): the arithmetic
mean stays 0.5, \(F\) collapses. Always check a measure on the trivial classifiers "always positive" and "always negative".

*Slides: Performance Evaluation (cont.) (accuracy, F-measure), Geek Break "Why not average? (1/3)", "(2/3)", "(3/3)"*

## Thresholds and the ROC curve {#roc}

Many classifiers threshold a single number -- a posterior, or directly a feature like the eye pressure in the glaucoma
example: decide "positive" if \(x>\theta\). As long as the classes overlap, no threshold removes both errors: moving
\(\theta\) shrinks the false negatives and grows the false positives. Which mistake is worse is decided by the
application (cancer screening, aircraft gears), i.e. by the **costs**: with equal priors and densities
\(\mathcal N(x;0,1)\), \(\mathcal N(x;2.5,1)\) the best \(\theta\) is 1.25 for equal costs and 0.33 if a miss costs ten times
more. Sweeping \(\theta\) gives the **ROC curve**, the true positive rate over the false positive rate. A single classifier
is one point; \((0,1)\) is perfect, the diagonal is guessing, below the diagonal something went wrong. The curve is fixed
by the two densities -- \(\theta\) only picks a point on it. The **AUC** summarizes it (1: perfect, 0.5: random); TPR and FPR
are computed within one class each, so the ROC curve does not depend on the priors.

<div class="pr-demo" data-demo="01_introduction/roc"></div>

**Try this:**

1. Set \(\theta = 0.5, 1.6, 2.5\) and compare with the points 1-3 on the slide *From Threshold to ROC Curve*.
2. Set the cost ratio to 10 : 1 and press *θ with minimal cost*: \(\theta\) moves to 0.33.
3. Set the separation \(d=0\): the ROC curve is the diagonal, AUC = 0.5.

*Slides: Performance Evaluation (cont.) (ROC curves, glaucoma example, threshold decision, AUC), Geek Break "Which mistake is worse? (1/2)", "(2/2)", From Threshold to ROC Curve*

## AUC as a probability {#auc}

The AUC is the probability that a random positive gets a higher score than a random negative. On a test set: sort the
scores and lower \(\theta\) past one score after the other; a positive moves the ROC curve **up** by \(1/n_+\), a negative
**right** by \(1/n_-\). The unit square splits into \(n_+\times n_-\) cells, one per (positive, negative) pair, and a cell lies
under the curve exactly if its positive has the higher score. Hence AUC = (correctly ranked pairs)\(/(n_+ n_-)\), the
Mann--Whitney \(U\) statistic; ties count one half. For two Gaussians, AUC \(= \Phi(d/\sqrt2)\approx 0.96\) for \(d=2.5\). The
AUC depends only on the ranking: any monotone rescaling of the scores leaves it unchanged.

<div class="pr-demo" data-demo="01_introduction/auc"></div>

**Try this:**

1. On the slide example count the green lines: 7 of 9 -- and the green cells of the staircase.
2. Drag the negative at 0.8 below 0.4: every pair is ranked correctly and the AUC is 1, although no score of a positive
   changed.

*Slides: Geek Break "AUC as a probability (1/3) Count the ranked pairs", "(2/3) The ROC staircase", "(3/3) Many samples: densities"*

## Types of classifiers: k nearest neighbours {#knn}

Classifiers can be **statistical** (describe the data by probability distributions), **parametric** (a model with
parameters, e.g. a line or a Gaussian with \(\boldsymbol\mu\) and \(\mathbf\Sigma\)), **nonparametric** (use the training data
directly), linear or nonlinear -- and the categories overlap: a Gaussian classifier is statistical and parametric. The
standard nonparametric example is the **k-nearest-neighbour** classifier: store all training samples, and give a new
\(\boldsymbol x\) the majority class of its \(k\) closest samples. 1-NN creates islands around single samples; larger \(k\)
smooths them; an odd \(k\) avoids ties for two classes.

<div class="pr-demo" data-demo="01_introduction/knn"></div>

**Try this:**

1. On the slide example, \(k=1\) says blue (the outlier next to \(\boldsymbol x\)), \(k=3\) votes 2 : 1 for orange.
2. Switch to the Iris petal data with all three species and drag \(\boldsymbol x\) through the overlap of versicolor and
   virginica.

The [programming exercise](../exercises/knn-toolbox.md) asks you to implement this classifier yourself.

*Slides: Types of Classifiers*

## Learning phase and inductive bias {#learning-phase}

A classifier is only as good as its training samples, and more samples are better. Learning is **supervised** (samples
with labels) or **unsupervised** (no labels; chapter 02). The cost of a classifier may depend on the training set size --
k-NN must store and search all samples. More data allows more parameters and more flexible models, at the price of
compute; fewer parameters with the same performance are only possible by injecting **knowledge about the task**, the
**inductive bias**. Deep learning did not make this obsolete: Sutton's "Bitter Lesson" says that general methods with
computation win in the long run, yet successful architectures still echo classical feature extraction (convolution
filters with pooling = filter banks with pooling).

*Slides: Learning Phase, Geek Break "Did deep learning make feature engineering obsolete?"*

## Reading the Gaussian {#gaussian}

The multivariate Gaussian appears in almost every chapter. Read it from the inside out, as an algorithm:

\[
\mathcal N(\boldsymbol x;\boldsymbol\mu,\mathbf\Sigma) = \frac{1}{\sqrt{\det(2\pi\mathbf\Sigma)}}
\exp\Bigl(-\tfrac12\,(\boldsymbol x-\boldsymbol\mu)^T\mathbf\Sigma^{-1}(\boldsymbol x-\boldsymbol\mu)\Bigr).
\]

**Center** (\(\boldsymbol x-\boldsymbol\mu\)), **normalize** by the spread, measure the **squared distance**
\(r^2 = (\boldsymbol x-\boldsymbol\mu)^T\mathbf\Sigma^{-1}(\boldsymbol x-\boldsymbol\mu)\), turn it into a **similarity**
\(e^{-r^2/2}\in(0,1]\), and **scale** so that the density integrates to 1. Worked example: \(\boldsymbol\mu = \boldsymbol 0\),
\(\mathbf\Sigma = \mathrm{diag}(4,1)\), \(\boldsymbol x = (2,1)^T\): normalized \((1,1)^T\), \(r^2=2\), \(e^{-1}=0.37\), factor
\(1/(4\pi) = 0.080\), density 0.029. The result is a density value, not a probability -- it can exceed 1 for a narrow
Gaussian. Computer science is largely this kind of translation: from a question about the world to mathematics to an
algorithm such as \(\operatorname{argmax}_y p(y)\,p(\boldsymbol x|y)\) -- the Bayes rule of the next chapter.

<div class="pr-demo" data-demo="01_introduction/gaussian"></div>

**Try this:**

1. Press *Slide example* and compare the five steps with the slide. The plain Euclidean distance would be \(\sqrt5\), not \(\sqrt2\).
2. Set \(\rho = 0.8\) and drag \(\boldsymbol x\) along the long axis of the ellipse and across it: equal Euclidean steps,
   very different \(r\).
3. Shrink \(\sigma_1\) and \(\sigma_2\) to 0.3: the density at \(\boldsymbol\mu\) exceeds 1.

*Slides: Geek Break "Memorize equations? (1/3) An equation is an algorithm", "(2/3) Run the algorithm by hand", "(3/3) Computer science translates"*

## Literature {#literature}

Duda, Hart, Stork: *Pattern Classification* (the classic for this lecture); Hastie, Tibshirani, Friedman: *The Elements of
Statistical Learning* (free online); Bishop: *Pattern Recognition and Machine Learning*; Niemann: *Klassifikation von
Mustern* (free online). The notation of the slides is what counts for the exam.

*Slides: Literature, Further Readings*

## Check your understanding

??? question "What is a feature vector, and where does it come from?"
    The numbers \(\boldsymbol c\in\mathbb R^d\) that feature extraction computes from a (preprocessed) pattern, e.g. sepal
    length and width of a flower. The classifier only sees this vector.

??? question "Why can a perfect training error be a bad sign?"
    A boundary flexible enough to classify every training sample also fits the noise of this particular sample (islands
    around single points). It does not reflect the class distributions and generalizes worse; performance must be measured
    on unseen test data.

??? question "Can more training data push the error to zero?"
    No. If the class densities overlap, the same feature vector occurs in both classes and every rule errs there; the
    Bayes error is a floor. Only new information -- a better feature or sensor -- lowers it.

??? question "A classifier reaches 99 % recognition rate on a data set with 1 % ill patients. Is it good?"
    Not necessarily: always saying "healthy" also gives 99 %. Look at the UAR (here 50 %), recall and precision per class.

??? question "Why does precision depend on the class priors, but the ROC curve does not?"
    TPR (recall) and FPR are each computed within one true class (a row of the confusion matrix). Precision divides by a
    column, which mixes positives and negatives, so it changes when the positive class becomes rarer.

??? question "What does AUC = 0.8 mean?"
    A randomly drawn positive sample gets a higher score than a randomly drawn negative one with probability 0.8.
