# 15 · Kernels

<div class="slide-links" markdown>
[Slides (PDF)](../slides/15_kernels.pdf){ .btn } [Slides (PowerPoint)](../slides/15_kernels.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - A non-linear feature transform \(\phi\) followed by a linear classifier gives non-linear decision boundaries.
    - The SVM (and the perceptron, PCA, nearest neighbour ...) use the samples only through inner products, so
      \(\boldsymbol x_i^T\boldsymbol x_j\) can be replaced by a **kernel** \(k(\boldsymbol x_i,\boldsymbol x_j) = \langle\phi(\boldsymbol x_i),\phi(\boldsymbol x_j)\rangle\)
      -- without ever computing \(\phi\), which may even be infinite-dimensional.
    - A symmetric function is a valid kernel if and only if all its kernel matrices are positive semidefinite (Mercer).
    - Kernel PCA is the eigenvalue problem \(\mathbf K\boldsymbol\alpha_i = m\lambda_i\boldsymbol\alpha_i\) of the centered \(m\times m\) kernel matrix.
    - Kernels can be built for non-vectorial data: sequences (DTW -- with care) and probability models (Fisher kernels).

## Why linear is not enough {#motivation}

A hyperplane is a very simple decision boundary. It is often too simple; it cannot handle classes that are not linearly
separable at all (think of one class surrounded by the other); noisy data cause problems that the soft margin only partly
solves; and the whole formulation needs feature *vectors*, so sequences or strings are excluded.

The way out: map the data with a **non-linear feature transform** into a (usually higher dimensional) space and use the
linear classifier there.

*Slides: Motivation*

## Everything is an inner product {#dual-representation}

From the SVM II chapter we know the dual form. With \(\boldsymbol\alpha = \sum_i\lambda_i y_i\boldsymbol x_i\) the decision function
and the dual problem read

\[
f(\boldsymbol x) = \sum_i \lambda_i y_i\,\boldsymbol x_i^T\boldsymbol x + \alpha_0,
\qquad
\max_{\boldsymbol\lambda}\; -\frac12\sum_{i,j}\lambda_i\lambda_j y_i y_j\,\boldsymbol x_i^T\boldsymbol x_j + \sum_i\lambda_i
\quad\text{s.t. } \boldsymbol\lambda\succeq 0,\ \sum_i\lambda_i y_i = 0 .
\]

The samples appear **only in inner products**, in training and in classification. The perceptron is no different: its weight
vector is the sum of the samples that triggered an update (set \(\mathcal E\)), so
\(F(\boldsymbol x) = \sum_{i\in\mathcal E} y_i\langle\boldsymbol x_i,\boldsymbol x\rangle + \sum_{i\in\mathcal E} y_i\).
This observation is the basis of the whole chapter.

*Slides: Dual Representation, Inner Product and the Perceptron*

## Feature transforms {#feature-transforms}

Choose \(\phi:\mathbb R^d\to\mathbb R^D\) so that the transformed samples \(\phi(\boldsymbol x_i)\) become linearly separable.
For one class inside a disk around the origin, \(\phi(\boldsymbol x) = (x_1^2, x_2^2)^T\) turns the disk
\(x_1^2 + x_2^2 < r^2\) into the half-plane \(z_1 + z_2 < r^2\): a straight line in feature space is a circle in the input space.
It is the non-linearity of \(\phi\) that matters, not only the dimension (here \(D = d = 2\)).

The transform has to fit the data: for a disk around a shifted centre, \((x_2 - b)^2 = x_2^2 - 2bx_2 + b^2\) contains a linear
term, so \(x_2\) must be added as a feature. In general every quadratic boundary
\(a_0 + a_1x_1^2 + a_2x_2^2 + a_3x_1x_2 + a_4x_1 + a_5x_2 = 0\) is linear in \(\phi(\boldsymbol x) = (x_1^2, x_2^2, x_1x_2, x_1, x_2)^T\)
(\(a_0\) is the bias) -- \(D = 5\) for \(d = 2\), and \(D\) grows very fast with degree and dimension.

<div class="pr-demo" data-demo="15_kernels/lifting"></div>

**Try this:**

1. Choose *1-D: one class in the middle* with the *identity*: no threshold separates the classes. Switch to
   *squares + linear term*, i.e. \(\phi(x) = (x, x^2)\): in the right plot a line separates them, which is two thresholds in \(x\).
2. Choose *2-D: shifted disk*. With *squares* there are training errors; *squares + linear term* adds \(x_2\) and the circle fits.
3. Add a blue sample far outside: no quadratic boundary can be perfect any more.

*Slides: Feature Transforms, Feature Transforms (cont.)*

## Kernel functions: inner products without φ {#kernel-functions}

In the SVM a feature transform only replaces \(\boldsymbol x_i^T\boldsymbol x\) by \(\langle\phi(\boldsymbol x_i),\phi(\boldsymbol x)\rangle\);
even distances need nothing else:
\(\|\phi(\boldsymbol x)-\phi(\boldsymbol x')\|^2 = \langle\phi(\boldsymbol x),\phi(\boldsymbol x)\rangle - 2\langle\phi(\boldsymbol x),\phi(\boldsymbol x')\rangle + \langle\phi(\boldsymbol x'),\phi(\boldsymbol x')\rangle\).
A **kernel function** is a symmetric \(k(\boldsymbol x,\boldsymbol x')\) with

\[
k(\boldsymbol x,\boldsymbol x') = \langle\phi(\boldsymbol x),\phi(\boldsymbol x')\rangle \quad\text{for some feature map }\phi .
\]

Evaluating \(k\) is usually much cheaper than computing \(\phi\). Example: \(k(\boldsymbol x,\boldsymbol x') = (\boldsymbol x^T\boldsymbol x')^2\)
on \(\mathbb R^2\) belongs to \(\phi(\boldsymbol x) = (x_1^2, \sqrt2\,x_1x_2, x_2^2)^T\). For \(\boldsymbol x = (1,2)^T\),
\(\boldsymbol x' = (3,1)^T\): \(9 + 12 + 4 = 25 = 5^2\). For \((\boldsymbol x^T\boldsymbol x')^5\) on \(16\times16\) images the explicit
\(\phi\) has \(\binom{260}{5}\approx 9.5\cdot10^9\) features; the kernel needs 256 products, one sum and one power.

<div class="pr-demo" data-demo="15_kernels/tworoads"></div>

**Try this:** check the slide's numbers at \(\boldsymbol x = (1,2)\), \(\boldsymbol x' = (3,1)\). Make the two vectors orthogonal: the
kernel value and all three products' sum drop to 0, although single products need not. Then move the sliders to \(d = 256\),
\(p = 5\).

*Slides: Feature Transforms (cont.), Kernel Functions, Kernel Functions (cont.)*

## The kernel matrix and Mercer's theorem {#kernel-matrix}

For samples \(\boldsymbol x_1,\dots,\boldsymbol x_m\) the **kernel matrix** (Gram matrix) is \(\mathbf K = [k(\boldsymbol x_i,\boldsymbol x_j)]_{i,j}\in\mathbb R^{m\times m}\):
all pairwise similarities in feature space, and all the SVM dual needs. It is always **positive semidefinite**:

\[
\boldsymbol c^T\mathbf K\boldsymbol c = \sum_{i,j}c_ic_j\langle\phi(\boldsymbol x_i),\phi(\boldsymbol x_j)\rangle
= \Big\|\sum_i c_i\phi(\boldsymbol x_i)\Big\|^2 \ge 0 .
\]

Typical kernels: linear \(\langle\boldsymbol x,\boldsymbol x'\rangle\), polynomial \((\langle\boldsymbol x,\boldsymbol x'\rangle+1)^p\), Laplacian RBF
\(e^{-\|\boldsymbol x-\boldsymbol x'\|_1/\sigma^2}\), Gaussian RBF \(e^{-\|\boldsymbol x-\boldsymbol x'\|_2^2/\sigma^2}\) and the sigmoid
\(\tanh(\alpha\langle\boldsymbol x,\boldsymbol x'\rangle+\beta)\) (which is not positive semidefinite for all \(\alpha,\beta\)). Which functions are
kernels? **Mercer's theorem**: a symmetric \(k\) with \(\iint f(\boldsymbol x)f(\boldsymbol x')k(\boldsymbol x,\boldsymbol x')\,d\boldsymbol x\,d\boldsymbol x'\ge 0\)
for all square integrable \(f\) -- the continuous version of \(\boldsymbol c^T\mathbf K\boldsymbol c\ge0\) -- can be written as
\(\sum_i\lambda_i\phi_i(\boldsymbol x)\phi_i(\boldsymbol x')\) with \(\lambda_i\ge0\). In practice: one negative eigenvalue of a kernel
matrix proves that no \(\phi\) exists.

<div class="pr-demo" data-demo="15_kernels/kernelmatrix"></div>

**Try this:**

1. Gaussian kernel, slide samples: diagonal 1, neighbours large, distant samples near 0 -- as in the slide figure. Make
   \(\sigma^2\) tiny (\(\mathbf K\to\mathbf I\)) and large (all entries near 1): the eigenvalues stay \(\ge 0\).
2. Choose \(|x - x'|\) with the Geek Break samples \(0, 0.5, \dots, 2\): four negative eigenvalues (\(-2.618, \dots\)), as on the slide.
3. Try the sigmoid kernel with different \(\alpha, \beta\): some settings give negative eigenvalues -- it is not always a valid kernel.

*Slides: Kernel Functions (cont.) (kernel matrix, lemma, typical kernels, Mercer's theorem), Geek Break "Infinitely many features (4/4) When no φ exists"*

## Infinitely many features {#infinite-features}

How many features does the Gaussian kernel have? In 1-D, split the exponent:
\(k(x,x') = e^{-x^2/\sigma^2}\,e^{-x'^2/\sigma^2}\,e^{2xx'/\sigma^2}\). The mixed factor is an infinite Taylor series, and every term
factorizes into a part of \(x\) times the same part of \(x'\):

\[
k(x,x') = \sum_{n=0}^{\infty}\phi_n(x)\,\phi_n(x'),\qquad
\phi_n(x) = e^{-x^2/\sigma^2}\sqrt{\frac{(2/\sigma^2)^n}{n!}}\;x^n .
\]

So \(\phi(x)\) is an infinitely long vector -- the kernel trick lets a linear method work in that space at the price of one
\(\exp\).

<div class="pr-demo" data-demo="15_kernels/taylor"></div>

**Try this:** at \(x = 1\), \(\sigma = 1\) compare the largest error for \(N = 2, 4, 8\) with the slide (0.67, 0.28, 0.019). Then set
\(x = 2\): even \(N = 8\) is off by 0.64 -- no finite \(N\) is exact everywhere.

*Slides: Geek Break "Infinitely many features (1/4)-(3/4)"*

## The kernel trick {#kernel-trick}

In *any* algorithm formulated with a positive semidefinite kernel we may replace that kernel by another one. Starting from the
linear kernel \(\langle\boldsymbol x,\boldsymbol x'\rangle\), this turns linear methods (SVM, perceptron, PCA, nearest neighbour, ...) into
non-linear ones that work in the feature space without computing it. The **kernel perceptron** is the perceptron with
\(F(\boldsymbol x) = \sum_{i\in\mathcal E} y_i\,k(\boldsymbol x_i,\boldsymbol x) + \sum_{i\in\mathcal E} y_i\): the update "add the mistake
to \(\mathcal E\)" stays exactly the same.

<div class="pr-demo" data-demo="15_kernels/kperceptron"></div>

**Try this:**

1. Run with the *linear* kernel: the ring is not linearly separable and the perceptron stops only after 1000 updates.
2. Switch to the polynomial kernel with \(p = 2\) and run: a closed curve separates the classes after a few updates.
3. Gaussian kernel with \(\sigma^2 = 0.1\): it fits every sample, with a very wiggly boundary.

*Slides: Inner Product and the Perceptron, Kernel Functions (cont.) (The Kernel Trick)*

## Gaussian RBF kernel: a sum of bumps {#rbf-intuition}

With the Gaussian kernel the SVM decision function is a sum of bumps, one per support vector, with height \(\lambda_iy_i\):

\[
f(x) = \sum_i\lambda_iy_i\,e^{-(x_i - x)^2/\sigma^2} + \alpha_0 .
\]

Small \(\sigma\) gives narrow bumps and a wiggly boundary (overfitting); large \(\sigma\) gives smooth, almost linear boundaries.
Far away from all samples every bump vanishes and \(f(x)\to\alpha_0\).

<div class="pr-demo" data-demo="15_kernels/bumps"></div>

**Try this:**

1. With the slide data, \(\sigma^2 = 1\), \(C = 10\): six support vectors and \(\alpha_0 = -0.32\), as on the slide; \(f = \pm1\) exactly
   at the support vectors.
2. Make \(\sigma^2\) small: every sample becomes a support vector with its own bump.
3. Drag a blue sample into the orange region and lower \(C\): the SVM gives up on it instead of bending around it.

*Slides: Gaussian RBF Kernel: Intuition*

## Kernel SVMs with soft margins {#kernel-svm}

The soft-margin SVM keeps its dual, with \(\boldsymbol x_i^T\boldsymbol x_j\) replaced by \(k(\boldsymbol x_i,\boldsymbol x_j)\) and the box
\(0\le\lambda_i\le C\). The meta-parameter \(C\) trades margin width against violations: smaller \(C\) makes violations cheaper, so
the margin widens and more samples become support vectors. With the polynomial kernel \(\langle\boldsymbol x,\boldsymbol x'\rangle^2\) the
boundary is a conic section; with the Gaussian RBF kernel \(e^{-\gamma\|\boldsymbol x-\boldsymbol x'\|^2}\) it can enclose one class.
\(C\) and \(\gamma\) are tuned together on validation data (grid search with cross-validation), not on the training error.

<div class="pr-demo" data-demo="15_kernels/kernelsvm"></div>

**Try this:**

1. *Two overlapping blobs*, linear kernel: move \(C\) from 1000 down to 0.1 and watch the number of support vectors grow and the
   margin widen, as in the slide sequence \(C = 10, 1, 0.1\).
2. *One class surrounded*: linear fails, \(\langle\boldsymbol x,\boldsymbol x'\rangle^2\) draws an ellipse, the Gaussian kernel a closed curve.
3. *XOR* with the Gaussian kernel: increase \(\gamma\) until the boundary starts to wrap around single samples.

*Slides: Kernel SVMs with Soft Margins, Kernel SVMs with Soft Margins (cont.)*

## Kernel PCA {#kernel-pca}

PCA finds the eigenvectors of the scatter matrix \(\boldsymbol\Sigma = \frac1m\sum_i\boldsymbol x_i\boldsymbol x_i^T\) (zero-mean data). Each
eigenvector lies in the span of the samples, \(\boldsymbol e_i = \sum_k\alpha_{i,k}\boldsymbol x_k\). Inserting this into
\(\boldsymbol\Sigma\boldsymbol e_i = \lambda_i\boldsymbol e_i\) and multiplying by every \(\boldsymbol x_l^T\) leaves only inner products -- replace
them by a kernel and write it in matrix form:

\[
\mathbf K^2\boldsymbol\alpha_i = m\lambda_i\mathbf K\boldsymbol\alpha_i
\quad\Longrightarrow\quad
\mathbf K\boldsymbol\alpha_i = m\lambda_i\,\boldsymbol\alpha_i .
\]

The components \(\boldsymbol e_i = \sum_k\alpha_{i,k}\phi(\boldsymbol x_k)\) live in feature space and cannot be computed, but the
projection of a new sample can: \(c = \phi(\boldsymbol x)^T\boldsymbol e_i = \sum_k\alpha_{i,k}\,k(\boldsymbol x,\boldsymbol x_k)\). For unit-length
components, scale \(\boldsymbol\alpha_i\) so that \(m\lambda_i\|\boldsymbol\alpha_i\|^2 = 1\).

The derivation assumes zero-mean features *in feature space*. Centering is done on the kernel matrix alone:
\(\tilde{\mathbf K} = \mathbf H\mathbf K\mathbf H\) with \(\mathbf H = \mathbf I - \frac1m\boldsymbol 1\boldsymbol 1^T\), i.e.
\(\tilde K_{ij} = K_{ij}\) minus the mean of row \(i\), minus the mean of column \(j\), plus the grand mean.

<div class="pr-demo" data-demo="15_kernels/kpca"></div>

**Try this:**

1. With \(\sigma^2 = 2\) (the slide setting) the first kernel principal component separates the rings, in the ranges given on the
   slide, while linear PCA (eigenvalues 2.34 and 2.56) mixes them.
2. Untick *center*: all entries of \(\mathbf K\) are positive, so the first eigenvector has entries of one sign only -- it describes
   the mean of the \(\phi(\boldsymbol x_i)\) rather than their spread.
3. Drag the cross from the centre outwards: its first kernel component moves from the inner-ring values to the outer-ring values.

Even with the linear kernel the kernel formulation can pay off: for \(m = 50\) images of \(1024^2\) pixels, PCA needs the
eigenvectors of a \(2^{20}\times2^{20}\) matrix \(\mathbf X^T\mathbf X\), kernel PCA those of the \(50\times50\) matrix
\(\mathbf K = \mathbf X\mathbf X^T\). Both share their non-zero eigenvalues, and \(\boldsymbol e_i = \mathbf X^T\boldsymbol\alpha_i\) (the trick
behind eigenfaces).

*Slides: Kernel PCA, Kernel PCA (cont.), Kernel PCA: Example*

## Kernels for sequences: dynamic time warping {#dtw}

Not all data are vectors: in speech recognition each utterance is a sequence of feature vectors, and sequences have different
lengths. We need a kernel on \(\mathcal X^*\), the set of all finite sequences. **Dynamic time warping** (DTW) aligns two
sequences \(\langle\boldsymbol x_1,\dots,\boldsymbol x_p\rangle\) and \(\langle\boldsymbol y_1,\dots,\boldsymbol y_q\rangle\) by index maps \(v, w\)
(the warping path, monotone from the first to the last frames) with minimal total cost, found by dynamic programming:

\[
D = \frac1p\sum_k\|\boldsymbol x_{v(k)} - \boldsymbol y_{w(k)}\|_2,\qquad k_{\text{DTW}} = e^{-D}.
\]

Indices may repeat, so the path can be longer than both sequences; dividing by \(p\) (or by the path length) is only a
normalization convention.

<div class="pr-demo" data-demo="15_kernels/dtw"></div>

**Try this:** reproduce the slide example: 9 index pairs, accumulated cost 1 (only \(|x_2 - y_4| = |1 - 2|\) contributes). Then
choose *same shape, shifted in time*: the cost is 0 although the sequences differ frame by frame.

*Slides: Kernels for Feature Sequences, Kernels for Feature Sequences (cont.)*

## Is DTW a kernel? {#dtw-kernel}

"exp of a distance" gives a similarity, not automatically a kernel. DTW is not even a metric: for \(s_1 = (0)\), \(s_2 = (1)\),
\(s_3 = (1,1,1)\) we get \(D(s_2,s_3) = 0\) although \(s_2\neq s_3\), and \(D(s_1,s_3) = 3 > D(s_1,s_2) + D(s_2,s_3) = 1\). If a
\(\phi\) existed, \(\|\phi(s_2)-\phi(s_3)\|^2 = 1 - 2 + 1 = 0\) would force \(k(s_1,s_2) = k(s_1,s_3)\) -- but \(0.37\neq 0.05\). The Gram
matrix has the eigenvalue \(-0.050\). Repairs: **shift** (\(\mathbf K + |\lambda_{\min}|\mathbf I\)), **clip** (set negative eigenvalues to
0), or better a kernel that is positive semidefinite by construction, such as the global alignment kernel, which sums over all
alignments.

<div class="pr-demo" data-demo="15_kernels/dtwgram"></div>

**Try this:** check the slide numbers (eigenvalues \(-0.050, 0.968, 2.082\)). Then try three sequences without warping tricks, e.g.
`0`, `1`, `2`: no negative eigenvalue appears -- one example can disprove a kernel, but never prove one.

*Slides: Geek Break "Is DTW a kernel? (1/3)-(3/3)"*

## Fisher kernels {#fisher-kernels}

A second way to kernels for complex data starts from a probability model \(p(\boldsymbol x;\boldsymbol\theta)\). The **Fisher score**
\(\mathbf J_{\boldsymbol\theta}(\boldsymbol x) = -\frac{\partial}{\partial\boldsymbol\theta}\log p(\boldsymbol x;\boldsymbol\theta)\) has one component per
parameter, so every sample -- even a sequence -- becomes a fixed-length vector. With the Fisher information matrix
\(\mathbf I = E[\mathbf J_{\boldsymbol\theta}\mathbf J_{\boldsymbol\theta}^T]\) (expectation over \(\boldsymbol x\sim p(\boldsymbol x;\boldsymbol\theta)\)) there are two variants:

\[
k(\boldsymbol x,\boldsymbol x') = \mathbf J_{\boldsymbol\theta}^T(\boldsymbol x)\,\mathbf J_{\boldsymbol\theta}(\boldsymbol x')
\qquad\text{or}\qquad
k(\boldsymbol x,\boldsymbol x') = \mathbf J_{\boldsymbol\theta}^T(\boldsymbol x)\,\mathbf I^{-1}\mathbf J_{\boldsymbol\theta}(\boldsymbol x') .
\]

For \(\mathcal N(x;\mu,\sigma^2)\) at \(\mu = 0,\sigma = 1\): \(\mathbf J(x) = -(x, x^2-1)^T\), \(\mathbf I = \operatorname{diag}(1, 2)\) and
\(k(x,x') = xx' + \frac12(x^2-1)(x'^2-1)\) -- a quadratic kernel derived from the model. The typical application is learning from
partially labeled data: fit the generative model on all data, labeled and unlabeled, and train the SVM on the few labels.

<div class="pr-demo" data-demo="15_kernels/fisher"></div>

**Try this:**

1. With the slide data the classes are not separable in \(x\), but in the score space the samples lie on a parabola and a line
   separates them.
2. Press *Fit μ, σ*: the model is fitted without labels, yet its score features serve the classifier. Move \(\mu\) and
   \(\sigma\): the samples stay on a parabola and stay separable -- for a Gaussian the scores are an affine change of \((x, x^2)\).
3. Drag an orange square into the middle of the blue class: now no line separates them, and no quadratic kernel can help.

*Slides: Fisher Kernels, Fisher Kernels (cont.), Fisher Kernels: Example*

## Fisher information as curvature {#fisher-information}

For one parameter the score \(s(x) = \frac{\partial}{\partial\theta}\log p(x;\theta)\) has mean zero, and its mean square is the Fisher
information \(I = E[s^2]\) (for a Gaussian mean, \(I = 1/\sigma^2\)). A Taylor expansion of the Kullback--Leibler divergence gives

\[
\mathrm{KL}(\theta\,\|\,\theta+\delta) \approx \tfrac12\,I\,\delta^2 ,
\]

a parabola whose curvature is the Fisher information; with many parameters, \(\frac12\boldsymbol\delta^T\mathbf I\boldsymbol\delta\). The inverse
\(\mathbf I^{-1}\) in the kernel makes it independent of the units of the parameters.

<div class="pr-demo" data-demo="15_kernels/klcurvature"></div>

**Try this:** for the coin with \(\theta = 0.3\) compare \(\delta = 0.1\) (KL 0.0216 vs. 0.0238) and \(\delta = 0.2\) with the slide. Move
\(\theta\) towards 0 or 1: \(I\) explodes, the model notices small changes much faster. For the Gaussian mean the parabola is exact.

*Slides: Geek Break "Fisher information (1/3)-(3/3)"*

## Check your understanding

??? question "What are the properties of a kernel function?"
    It is symmetric and equals an inner product \(\langle\phi(\boldsymbol x),\phi(\boldsymbol x')\rangle\) for some feature map \(\phi\);
    equivalently, all its kernel matrices are positive semidefinite (Mercer's condition).

??? question "What is the kernel matrix, and why must it be positive semidefinite?"
    \(K_{ij} = k(\boldsymbol x_i,\boldsymbol x_j)\) for all pairs of training samples. \(\boldsymbol c^T\mathbf K\boldsymbol c\) is the squared length of
    \(\sum_ic_i\phi(\boldsymbol x_i)\), so it cannot be negative; this also makes the SVM dual concave.

??? question "What is the kernel trick?"
    Replace every inner product of an algorithm by a kernel -- or one kernel by another. The algorithm then works linearly in the
    feature space of the kernel without computing \(\phi\).

??? question "Why does the Gaussian kernel give wiggly boundaries for small σ?"
    \(f\) is a sum of bumps of width \(\sigma\) around the support vectors. Narrow bumps can follow single samples, so the boundary
    bends around them (overfitting); wide bumps overlap and give smooth boundaries.

??? question "Why do we have to center the kernel matrix in kernel PCA, and how?"
    The derivation assumes zero-mean features in feature space. Since \(\phi\) is unknown we center \(\mathbf K\) instead:
    \(\tilde{\mathbf K} = \mathbf H\mathbf K\mathbf H\), \(\mathbf H = \mathbf I - \frac1m\boldsymbol 1\boldsymbol 1^T\).

??? question "How can we use kernels for string or sequence comparison, and what is the pitfall?"
    Build a kernel from a sequence distance, e.g. \(e^{-D}\) with the DTW distance. But DTW is not a metric and \(e^{-D}\) is not
    positive semidefinite in general: check the eigenvalues, repair (shift, clip) or use a kernel that is positive semidefinite by
    construction (global alignment kernel, Fisher kernel).
