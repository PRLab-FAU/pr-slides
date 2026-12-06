# 21 · AdaBoost

<div class="slide-links" markdown>
[Slides (PDF)](../slides/21_adaboost.pdf){ .btn } [Slides (PowerPoint)](../slides/21_adaboost.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Boosting combines many *weak* classifiers, each only slightly better than guessing, into a strong committee \(G(\boldsymbol x) = \operatorname{sign}\sum_t\alpha_t G_t(\boldsymbol x)\).
    - AdaBoost re-weights the training samples: misclassified samples gain weight by \(e^{\alpha_t}\), with \(\alpha_t = \log\frac{1-\mathsf{err}_t}{\mathsf{err}_t}\).
    - AdaBoost is forward stagewise additive modelling with the exponential loss \(e^{-yf(\boldsymbol x)}\); the training error falls exponentially as long as every weak learner has an edge over guessing.
    - The exponential loss punishes large negative margins hard: AdaBoost is sensitive to noisy labels.
    - Viola and Jones' face detector: rectangle features via the integral image, AdaBoost as feature selection, and a cascade that rejects most windows after a few features.

## Boosting: a committee of weak classifiers {#boosting}

A **weak classifier** is one whose error rate is only slightly better than random guessing -- a decision stump (a threshold
on a single feature) or a single line. Boosting applies it repeatedly to *modified* versions of the data and combines the
resulting sequence \(G_1,\dots,G_T\) by a weighted majority vote:

\[
G(\boldsymbol x) = \operatorname{sign}\Big(\sum_{t=1}^T\alpha_t\,G_t(\boldsymbol x)\Big), \qquad y\in\{-1,+1\}.
\]

The data are modified only through sample weights \(w_1,\dots,w_m\): they start at \(w_i = 1/m\), so the first classifier is
trained in the usual way. Afterwards misclassified samples get larger weights and correctly classified samples smaller ones;
hard samples gain more and more influence, and each new classifier is forced to concentrate on what its predecessors got
wrong. With labels \(\pm1\) the product \(y\,G(\boldsymbol x)\) is \(+1\) for a correct and \(-1\) for a wrong decision; the
training error rate is \(\overline{\mathsf{err}} = \frac1m\sum_i I(y_i\ne G(\boldsymbol x_i))\).

*Slides: Boosting Methods, Boosting Methods (cont.)*

## The AdaBoost algorithm {#adaboost}

Initialize \(w_i = 1/m\). In every round \(t = 1,\dots,T\):

1. fit the weak classifier \(G_t\) to the training data using the weights \(\boldsymbol w\);
2. compute its weighted error \(\mathsf{err}_t = \sum_i w_i I(y_i\ne G_t(\boldsymbol x_i)) / \sum_i w_i\);
3. compute its vote \(\alpha_t = \log\frac{1-\mathsf{err}_t}{\mathsf{err}_t}\);
4. update \(w_i \leftarrow w_i\exp[\alpha_t I(y_i\ne G_t(\boldsymbol x_i))]\) -- only the mistakes gain weight.

Output \(G(\boldsymbol x) = \operatorname{sign}\big(\sum_t\alpha_t G_t(\boldsymbol x)\big)\). On the toy example of the slides
(ten points on a line, labels \(+\,+\,+\,-\,-\,-\,+\,+\,-\,-\)) no single stump works, but three do.

<div class="pr-demo" data-demo="21_adaboost/toy"></div>

**Try this:**

1. Press *Next round* three times and compare with the table on the slide: \(x < 3.5\) (err 0.200, \(\alpha = 1.39\)),
   \(x < 8.5\) (0.188, 1.47), \(x > 6.5\) (0.192, 1.44). After round 1 the two misses weigh 0.25 each -- four times as much as
   the others.
2. Watch the bottom plot: \(f_3\) is a staircase of three steps whose sign is correct on all ten samples. After two stumps
   samples 4, 5, 6 were still wrong.
3. Click a bar to flip a label, e.g. make \(x = 5\) positive, and run again: AdaBoost needs more rounds.

*Slides: AdaBoost, AdaBoost on a Toy Example*

## The classifier weight αₜ {#classifier-weight}

This version is *discrete* AdaBoost: every \(G_t\) returns a class label (Real AdaBoost uses real-valued outputs), and in
each round one usually takes the best weak classifier from a family, e.g. the best stump over all features and thresholds.
The vote \(\alpha_t = \log\frac{1-\mathsf{err}_t}{\mathsf{err}_t}\) is large for accurate classifiers, zero for
\(\mathsf{err}_t = \frac12\) (a guesser gets no vote) and would be negative above \(\frac12\). Hence the only requirement on
the weak learner: it must beat guessing. The weight factor of the mistakes is \(e^{\alpha_t} = \frac{1-\mathsf{err}_t}{\mathsf{err}_t}\)
-- 4 for \(\mathsf{err} = 0.2\).

<div class="pr-demo" data-demo="21_adaboost/alpha"></div>

**Try this:** move \(\mathsf{err}_t\) towards \(\frac12\): \(\alpha_t\) and the depth of the minimum of \(J(\beta)\) vanish together.
Then read the number of rounds after which zero training errors are guaranteed (see [error bound](#error-bound)) for
\(m = 10\) and \(m = 10\,000\).

*Slides: AdaBoost (cont.) -- notes, Exponential Loss (cont.) -- \(\beta_t\)*

## A 2-D example: boosting lines {#example-2d}

In the example of Matas and Šochman the blue class is a compact cloud surrounded by an orange ring. No single line separates
them, so a linear classifier is a weak learner here. Round after round, the weight concentrates on the samples near the
class border, and the weighted vote of many lines approximates the round border by a polygon: boosting weak *linear*
classifiers gives a *non-linear* decision boundary. Historically, this answered a theoretical question: Kearns and Valiant
asked whether every weak learner (error at most \(\frac12 - \gamma\) for *every* weighting of the data) is secretly a strong
one; Schapire proved it by construction, and AdaBoost (Freund and Schapire) grew out of that proof.

<div class="pr-demo" data-demo="21_adaboost/boost2d"></div>

**Try this:**

1. Press *Next round* a few times and watch the markers: misclassified samples grow, easy ones shrink. After *+100 rounds*
   the training error is 0, and it always stays below the orange bound.
2. Switch to axis-parallel *stumps*: the border becomes a staircase polygon.
3. Set *flipped labels* to 20 % and run 400 rounds: the training error still falls towards 0, but the weight piles up on the
   wrong labels and the test error rises again (see [overfitting](#overfitting)).

*Slides: AdaBoost (cont.) -- example from J. Matas and J. Šochman, Geek Break "Can a committee of weak classifiers become
perfect?"*

## AdaBoost minimizes the exponential loss {#exponential-loss}

Boosting fits an **additive model** \(f_T(\boldsymbol x) = \sum_t\beta_t\,b(\boldsymbol x;\boldsymbol\gamma_t)\) -- like a
one-hidden-layer network, wavelets or trees. Fitting all \(\beta_t,\boldsymbol\gamma_t\) jointly to a loss \(L\) is hard;
**forward stagewise** modelling adds one basis function at a time and never changes the earlier ones:

\[
(\beta_t, G_t) = \arg\min_{\beta,G}\sum_{i=1}^m L\big(y_i, f_{t-1}(\boldsymbol x_i) + \beta G(\boldsymbol x_i)\big).
\]

With the exponential loss \(L(y,f) = e^{-yf}\) the frozen part factors out as a sample weight
\(w_i^{(t)} = e^{-y_if_{t-1}(\boldsymbol x_i)}\) -- the current loss of each sample. Splitting the sum into correct and wrong
samples gives \((e^\beta - e^{-\beta})\sum_i w_i^{(t)}I(y_i\ne G(\boldsymbol x_i)) + e^{-\beta}\sum_i w_i^{(t)}\): for any
\(\beta > 0\) the best \(G_t\) minimizes the weighted error, and minimizing over \(\beta\) gives

\[
\beta_t = \frac12\log\frac{1-\mathsf{err}_t}{\mathsf{err}_t} = \frac{\alpha_t}{2}, \qquad
w_i^{(t+1)} = w_i^{(t)}\,e^{\alpha_t I(y_i\ne G_t(\boldsymbol x_i))}\,e^{-\beta_t}.
\]

The factor \(e^{-\beta_t}\) is the same for all samples and disappears in the normalization: this *is* AdaBoost. In the toy
example, the weights after two rounds, \(e^{-y_if_2(x_i)}\) normalized, are exactly \(0.038\), \(0.154\) and \(0.167\) -- the
AdaBoost weights of round 3. The staircase \(f_3 = \beta_1G_1 + \beta_2G_2 + \beta_3G_3\) is drawn in the
[toy demo](#adaboost); \(J(\beta)\) in the [\(\alpha_t\) demo](#classifier-weight).

*Slides: Exponential Loss, Exponential Loss (cont.) -- additive model to comparison with AdaBoost*

## The training error falls exponentially {#error-bound}

The margin of a sample is \(z_i = y_if_T(\boldsymbol x_i)\), positive exactly if it is classified correctly. Since
\(I(z\le 0)\le e^{-z}\), the training error is at most the average exponential loss, and unrolling the normalized weights
shows that this average is a product of the normalizers \(Z_t = 2\sqrt{\mathsf{err}_t(1-\mathsf{err}_t)}\):

\[
\overline{\mathsf{err}} \le \frac1m\sum_{i=1}^m e^{-y_if_T(\boldsymbol x_i)} = \prod_{t=1}^T Z_t \le \exp\Big(-2\sum_{t=1}^T\gamma_t^2\Big),
\qquad \gamma_t = \tfrac12 - \mathsf{err}_t .
\]

Every round with an edge \(\gamma_t > 0\) multiplies the bound by \(Z_t < 1\). The training error is a multiple of \(1/m\), so
once the bound is below \(1/m\) no error is left: after \(T > \ln m/(2\gamma^2)\) rounds. In the toy example (\(\gamma\approx 0.3\))
the bound guarantees 13 rounds; 3 were enough. This is about the *training* error only.

*Slides: Geek Break "Error bound (1/3)--(3/3)"*

## Losses of the margin, and what AdaBoost estimates {#losses}

Compare the losses as functions of the margin \(z = yf(\boldsymbol x)\): the 0-1 loss is a step; the squared error
\((1-z)^2\) also punishes confidently *correct* samples; the exponential loss is a smooth upper bound on the 0-1 loss that keeps
decreasing for positive margins; the hinge loss of the SVM is zero beyond margin 1. The margin plays the role of the residual
in regression. With infinitely many samples, the expected loss at one input, \(p\,e^{-f} + (1-p)\,e^{f}\), is minimal at

\[
f^*(\boldsymbol x) = \frac12\log\frac{p(y=1\,|\,\boldsymbol x)}{p(y=-1\,|\,\boldsymbol x)}, \qquad
p(y=1\,|\,\boldsymbol x) = \frac{1}{1+e^{-2f^*(\boldsymbol x)}} :
\]

half the log-odds, the same target as logistic regression. The logistic loss \(\log(1+e^{-2yf})\) has the same minimizer but
much gentler weights: the weight of a sample in the next round is the slope of its loss, \(e^{-z}\) versus \(2/(1+e^{2z}) < 2\).
A wrong label at \(z = -3\) gets weight 20 under the exponential loss and 2 under the logistic loss (LogitBoost). This is why
AdaBoost degrades with noisy data and wrong labels.

<div class="pr-demo" data-demo="21_adaboost/losses"></div>

**Try this:** move the margin to \(-3\) and compare the weights. Then set \(p = 0.75\) and \(p = 0.9\): \(f^* = 0.55\) and
\(1.10\), and the logistic function of \(2f^*\) returns \(p\).

*Slides: Exponential Loss (cont.) -- loss comparison and discussion, Geek Break "What AdaBoost estimates (1/3)--(3/3)"*

## Face detection: rectangle features and the integral image {#face-detection}

The Viola--Jones detector (2001) made AdaBoost famous with three ideas. First, **rectangle features** adapted from Haar basis
functions: the sum of the pixels in the gray rectangles minus the sum in the white ones (two-, three- and four-rectangle
types). They respond to edges, lines and contrasts -- the eye region is darker than the cheeks. There are very many of them,
but each costs constant time with the **integral image**

\[
II(x,y) = \sum_{x'\le x,\;y'\le y} I(x',y') ,
\]

computed once per image. The values at the corners 1, 2, 3, 4 of a rectangle \(D\) are \(A\), \(A+B\), \(A+C\) and
\(A+B+C+D\), so the sum within \(D\) is \(4 + 1 - (2 + 3)\): four look-ups, whatever the size.

<div class="pr-demo" data-demo="21_adaboost/haar"></div>

**Try this:** drag the corners to make the rectangle larger: the direct sum needs more and more additions, the integral
image still four look-ups. Put a *top / bottom* feature over the eyes and cheeks and a *three-rectangle* feature over eyes and
nose bridge -- these are the first two features AdaBoost picks.

*Slides: Face Detection, Face Detection (cont.) -- features, integral image*

## AdaBoost as feature selection {#weak-classifier}

Each weak classifier uses a **single feature** \(f_j\) with a threshold \(\theta_j\) and a parity \(s_j\):
\(G_j(\boldsymbol x) = 1\) (face) if \(s_jf_j(\boldsymbol x) < s_j\theta_j\), else 0, for a sub-window \(\boldsymbol x\). In every
round AdaBoost picks the one feature (with its optimal threshold) that best separates the currently weighted samples, so after
\(T\) rounds the strong classifier uses only \(T\) of the huge number of features -- an aggressive feature selection. The
first two features compare the dark eyes with the brighter cheeks and with the bright bridge of the nose.

<div class="pr-demo" data-demo="21_adaboost/threshold"></div>

**Try this:** with equal weights the optimal threshold is \(\theta_j = 1.02\) with weighted error 0.13. Raise the weight of the
faces to 0.7 (missed faces were up-weighted): the threshold moves left to 0.70 to catch more faces -- this is how the
boosting weights change the weak classifier.

*Slides: Face Detection (cont.) -- boosting, weak classifier, best feature*

## The cascade {#cascade}

Even with fast features, evaluating the full boosted classifier on every sub-window is too slow, and almost all windows contain
no face. The **cascade** is a degenerate decision tree: every stage is an AdaBoost classifier that either rejects the window
for good or passes it on. Early stages are tiny (stage 1: two features, 100 % detection, about 40 % false positives); each
stage is trained on the windows that passed all previous ones. The final detector has 32 stages with 4667 features. Because
the rates multiply, \(D = \prod_l d_l\) and \(F = \prod_l f_l\), ten mediocre filters with \(d_l = 0.99\), \(f_l = 0.3\) give
\(D = 0.904\) and \(F = 5.9\cdot10^{-6}\). And since most windows are rejected early, a window costs on average about 8
features instead of 4667.

<div class="pr-demo" data-demo="21_adaboost/cascade"></div>

**Try this:** set L = 32 and lower the detection rate per stage to 0.95: almost 80 % of the faces are lost -- misses multiply,
too, so every \(d_l\) must be very close to 1. Then change the false-positive rate of the later stages and watch the expected
cost: the first stages dominate it.

*Slides: Face Detection (cont.) -- classifier cascade, final classifier, Geek Break "Cascade (1/2)", "Cascade (2/2)"*

## Does boosting overfit? {#overfitting}

The classical view says: every round adds parameters, so the model must eventually overfit. On clean data, boosting often keeps
improving even after the training error is zero: the extra rounds push the smallest *margins* (normalized vote
\(y_if_T(\boldsymbol x_i)/\sum_t\alpha_t\in[-1,1]\)) up, and large margins -- not the number of rounds -- bound the test error
(Schapire, Freund, Bartlett and Lee, 1998). With **label noise** it does overfit: every good classifier gets a flipped sample
wrong, so its weight grows round after round, and the model memorizes the wrong labels. Remedies: choose \(T\) by
cross-validation, shrink each step (\(\beta_t\) times a factor \(< 1\)), or use the logistic loss (LogitBoost). Try it with the
*flipped labels* slider in the [2-D demo](#example-2d).

*Slides: Geek Break "Boosting and overfitting (1/2)", "(2/2)"*

## Check your understanding

??? question "What is a weak classifier, and why must its weighted error be below ½?"
    One that is only slightly better than guessing. For \(\mathsf{err}_t < \frac12\) the vote \(\alpha_t\) is positive; at
    \(\frac12\) it is zero, above it the vote would be inverted. The error bound needs an edge \(\gamma_t > 0\) in every round.

??? question "How does AdaBoost change the sample weights, and why?"
    Misclassified samples are multiplied by \(e^{\alpha_t} = (1-\mathsf{err}_t)/\mathsf{err}_t\), then all weights are
    normalized. The next weak classifier is thereby forced to concentrate on the samples its predecessors got wrong. In the
    loss view, the weight is the current exponential loss \(e^{-y_if_{t-1}(\boldsymbol x_i)}\).

??? question "Which loss does AdaBoost minimize, and what are the consequences?"
    The exponential loss \(e^{-yf(\boldsymbol x)}\), by forward stagewise additive modelling. It upper-bounds the 0-1 loss
    (training error falls exponentially), its minimizer is half the log-odds, and it punishes large negative margins
    exponentially -- AdaBoost is sensitive to noisy labels.

??? question "Why is the integral image useful for face detection?"
    The sum over any rectangle costs four look-ups and three additions, independent of its size, so every rectangle feature is
    computed in constant time at any scale.

??? question "Why is the cascade both accurate and fast?"
    The false-positive rates of the stages multiply, so many mediocre stages give a tiny overall false-positive rate; most
    non-face windows are rejected by the first, very cheap stages, so on average only a few features are evaluated per window.
    The detection rates multiply as well, so each stage must detect almost all faces.
