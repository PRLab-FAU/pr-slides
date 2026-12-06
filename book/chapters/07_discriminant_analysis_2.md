# 07 · Discriminant Analysis II

<div class="slide-links" markdown>
[Slides (PDF)](../slides/07_discriminant_analysis_2.pdf){ .btn } [Slides (PowerPoint)](../slides/07_discriminant_analysis_2.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - After sphering, LDA can be reduced further to \(L\le K-1\) dimensions by a **PCA of the class centroids**.
    - PCA, rank-reduced LDA and Fisher's criterion all end in an **eigenvalue problem**; the Lagrange multiplier turns out
      to be the eigenvalue, i.e. the spread.
    - Fisher's direction \(\boldsymbol r^*\propto\mathbf S_\mathsf{W}^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_2)\) maximizes the
      generalized Rayleigh quotient; PCA ignores the labels and can keep exactly the useless direction.
    - Least squares on the labels \(\pm1\) gives a linear classifier; **ridge regression** adds \(\lambda\mathbf I\) to
      \(\mathbf X^T\mathbf X\), stabilizes the solution and is the MAP estimate under a Gaussian prior.

## Rank-reduced LDA: keep the centroids apart {#rank-reduced-lda}

After the sphering transform of [Discriminant Analysis I](06_discriminant_analysis.md) every class has the identity as
covariance. The only thing that still differs between the classes are the transformed centroids
\(\boldsymbol\mu'_y=\phi(\boldsymbol\mu_y)\). \(K\) points always lie in a space of dimension at most \(K-1\) (two points on a
line, three in a plane). If we want even fewer dimensions \(L\), we keep the subspace in which the projected centroids are
spread out most:

\[
\mathbf\Phi^* = \operatorname*{argmax}_{\mathbf\Phi}\ \frac1K\sum_{y=1}^K
\big(\mathbf\Phi(\boldsymbol\mu'_y-\bar{\boldsymbol\mu}')\big)^T\big(\mathbf\Phi(\boldsymbol\mu'_y-\bar{\boldsymbol\mu}')\big)
\quad\text{subject to}\quad \|\mathbf\Phi_i\|_2^2=1 .
\]

This is a PCA of the \(K\) centroids: the rows of \(\mathbf\Phi\) are the \(L\) eigenvectors of
\(\boldsymbol\Sigma_{\text{inter}}=\frac1K\sum_y(\boldsymbol\mu'_y-\bar{\boldsymbol\mu}')(\boldsymbol\mu'_y-\bar{\boldsymbol\mu}')^T\)
with the largest eigenvalues. Because all classes are round, distances along any line are directly comparable -- that is
why maximizing the spread of the centroids is the right criterion.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/centroids"></div>

**Try this:**

1. Press *Principal axis*: the spread equals the largest eigenvalue \(\lambda_1\approx1.03\) of the slide.
2. Press *Poor direction*: \(\boldsymbol\mu'_2\) and \(\boldsymbol\mu'_3\) land on the same point -- classes 2 and 3 can no
   longer be told apart.
3. Drag the three centroids onto one line. Now \(\lambda_2=0\): one dimension carries all class information.

*Slides: Rank Reduced Linear Discriminant Analysis, Keeping the Centroids Apart, Rank Reduced Linear Discriminant Analysis (cont.)*

## Constraints and Lagrange multipliers {#lagrange-multipliers}

Without the constraint \(\|\mathbf\Phi_i\|_2=1\) we could make the spread arbitrarily large by scaling \(\mathbf\Phi\). A
**Lagrange multiplier** turns the constrained problem into an unconstrained one with one extra unknown. Simple example:
maximize \(f(x,y)=x+y\) on the circle \(x^2+y^2=1\):

\[
L(x,y,\lambda)=x+y+\lambda(x^2+y^2-1),\qquad
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}=\frac{\partial L}{\partial\lambda}\stackrel{!}{=}0 .
\]

The first two equations say that the gradient of \(f\) is parallel to the normal of the circle; the third one gives back the
constraint. Result: \(x=y=1/\sqrt2\), \(f=\sqrt2\), \(\lambda=-1/\sqrt2\).

Careful with the letter \(\lambda\): a Lagrange multiplier is *solved for* and enforces the constraint exactly. A
**regularization weight** is a hyperparameter we *choose*; it only trades the penalty off against the objective. Minimizing
\(x^2+\lambda(x-1)^2\) gives \(x^*=\lambda/(1+\lambda)\), which reaches \(x=1\) only for \(\lambda\to\infty\).

<div class="pr-demo" data-demo="07_discriminant_analysis_2/lagrange"></div>

**Try this:**

1. Drag the point around the circle. Where are the green gradient and the blue normal parallel? There are two such points:
   the maximum and the minimum.
2. Move the penalty weight to \(\lambda=1, 4, 16\): the minimum moves to \(0.5, 0.8, 0.94\) -- close to the constraint, never on it.

*Slides: Excursus: Optimization with Constraints, Geek Break "Is λ a Lagrange multiplier or a regularization weight?"*

## PCA: the spread on the unit circle {#pca-unit-circle}

For one row \(\boldsymbol r\) of \(\mathbf\Phi\) and a covariance matrix \(\boldsymbol\Sigma\) we maximize the spread
\(\boldsymbol r^T\boldsymbol\Sigma\boldsymbol r\) subject to \(\boldsymbol r^T\boldsymbol r=1\). Setting the gradient of the
Lagrangian to zero gives

\[
2\boldsymbol\Sigma\boldsymbol r-2\lambda\boldsymbol r=\boldsymbol 0
\;\Rightarrow\;\boldsymbol\Sigma\boldsymbol r=\lambda\boldsymbol r,
\qquad \boldsymbol r^T\boldsymbol\Sigma\boldsymbol r=\lambda .
\]

The Lagrange multiplier *is* the eigenvalue, and the spread along an eigenvector equals its eigenvalue -- so we take the
eigenvectors of the largest eigenvalues. With the two identities from the Matrix Cookbook (the expectation
\(E[(\mathbf A\boldsymbol x)^T(\mathbf A\boldsymbol x)]=\operatorname{tr}(\mathbf A\boldsymbol\Sigma\mathbf A^T)+(\mathbf A\boldsymbol\mu)^T(\mathbf A\boldsymbol\mu)\)
and the derivative of \(\operatorname{tr}(\mathbf X\mathbf B\mathbf X^T)\)) the same calculation works for all rows at once and
gives \(\boldsymbol\Sigma_{\text{inter}}\mathbf\Phi^T=\mathbf\Phi^T\boldsymbol\Lambda'\). Ordinary PCA is the same equation with
the covariance of all features instead of the covariance of the centroids. The ratio
\(R(\boldsymbol r)=\boldsymbol r^T\boldsymbol\Sigma\boldsymbol r/\boldsymbol r^T\boldsymbol r\) is the **Rayleigh quotient**: it
swings between the smallest and the largest eigenvalue.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/rayleigh"></div>

**Try this:**

1. Drag \(\boldsymbol r\) around: the curve on the right is \(R(\varphi)=\lambda_1\cos^2(\varphi-30^\circ)+\lambda_2\sin^2(\varphi-30^\circ)\).
   Where does the circle touch a blue level set?
2. Note that the level sets are *narrow* along the data cloud: they are level sets of the quadratic form, not density contours.
3. Set \(\lambda_1=\lambda_2\): every direction is an eigenvector and PCA has no preferred axis.

*Slides: PCA: Spread on the Unit Circle, Rank Reduced Linear Discriminant Analysis (cont.) (Matrix Cookbook, derivative,
eigenvalue problem, algorithm), Geek Breaks "Whatever happened to matrixcookbook.com?", "The Rayleigh quotient (1/4)"*

## LDA as a two-step pipeline {#lda-pipeline}

The whole LDA consists of two linear steps:

1. **Within-class whitening:** decompose the joint class-centred covariance \(\widehat{\boldsymbol\Sigma}=\mathbf U\mathbf D\mathbf U^T\)
   and map \(\boldsymbol x\mapsto\mathbf\Phi_1\boldsymbol x\) with \(\mathbf\Phi_1=\mathbf D^{-1/2}\mathbf U^T\). Afterwards the
   intra-class scatter is the identity.
2. **PCA of the centroids:** keep the \(L\le K-1\) leading eigenvectors of the inter-class scatter of
   \(\boldsymbol\mu'_y=\mathbf\Phi_1\boldsymbol\mu_y\) as rows of \(\mathbf\Phi_2\).

The overall transform is \(\mathbf\Phi=\mathbf\Phi_2\mathbf D^{-1/2}\mathbf U^T\). For \(K=2\) step 2 simply projects onto the
line through the two whitened centroids.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/pipeline"></div>

**Try this:**

1. Increase the elongation: the classes stay round on the right, and the LDA direction on the left tilts away from the line
   connecting the means.
2. Rotate the classes with *tilt*. Why does the number of training errors hardly change?

*Slides: LDA as a Two-Step Pipeline*

## Fisher's criterion and the generalized Rayleigh quotient {#fisher-transform}

Fisher's original derivation looks for one line with direction \(\boldsymbol r\) (\(\|\boldsymbol r\|_2=1\)) on which the
projected samples \(\tilde x_i=\boldsymbol x_i^T\boldsymbol r\) of the two classes are best separated:

\[
J(\boldsymbol r)=\frac{|\tilde\mu_1-\tilde\mu_2|^2}{\tilde s_1^2+\tilde s_2^2}
=\frac{\boldsymbol r^T\mathbf S_\mathsf{B}\boldsymbol r}{\boldsymbol r^T\mathbf S_\mathsf{W}\boldsymbol r},
\qquad \mathbf S_\mathsf{B}=(\boldsymbol\mu_1-\boldsymbol\mu_2)(\boldsymbol\mu_1-\boldsymbol\mu_2)^T,\ \mathbf S_\mathsf{W}=\mathbf S_1+\mathbf S_2 .
\]

The numerator rewards distant projected means, the denominator punishes wide projected classes. Maximizing this
**generalized Rayleigh quotient** is the generalized eigenvalue problem \(\mathbf S_\mathsf{B}\boldsymbol r=\lambda\mathbf S_\mathsf{W}\boldsymbol r\).
Since \(\mathbf S_\mathsf{B}\boldsymbol r\) always points along \(\boldsymbol\mu_1-\boldsymbol\mu_2\), the solution needs no
eigenvectors at all:

\[
\boldsymbol r^*\propto\mathbf S_\mathsf{W}^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_2).
\]

\(\mathbf S_\mathsf{W}^{-1}\) tilts the mean difference towards the direction in which the classes are thin. Whitening with
\(\boldsymbol r=\mathbf S_\mathsf{W}^{-1/2}\boldsymbol s\) turns the generalized quotient into an ordinary one -- the same idea as
the two-step pipeline. For \(K>2\) classes the axes are the eigenvectors of \(\boldsymbol\Sigma_{\text{intra}}^{-1}\boldsymbol\Sigma_{\text{inter}}\),
equivalently: maximize \(\boldsymbol r^T\boldsymbol\Sigma_{\text{inter}}\boldsymbol r\) subject to
\(\boldsymbol r^T\boldsymbol\Sigma_{\text{intra}}\boldsymbol r=1\).

<div class="pr-demo" data-demo="07_discriminant_analysis_2/fisher"></div>

**Try this:**

1. Press *Mean difference* (\(J=2.02\)) and then *Fisher r\** (\(J=9.65\)), the numbers of the slide. On the Fisher direction
   the projected means are even a bit *closer* -- but the classes are much thinner.
2. Press *PCA (pooled cloud)*: the direction of largest total variance gives \(J=0.22\), the classes overlap almost completely.
3. Drag \(\boldsymbol\mu_2\) along the long axis of the ellipses. The orange numerator curve moves, the green denominator stays
   -- and \(J\) peaks between the two.

*Slides: Fisher Transform, Fisher Transform (cont.), Mean Difference vs. Fisher Direction, Geek Breaks "The Rayleigh quotient
(2/4)-(4/4)", PCA vs. LDA on the Same Data*

## Dimensionality reduction with PCA {#pca-point-cloud}

PCA needs no labels. It rotates the coordinate system onto the eigenvectors of the covariance; the eigenvalues are the
variances along these axes, and \(\lambda_1/(\lambda_1+\dots+\lambda_d)\) is the **fraction of variance explained** by the first
component. Keeping only the first \(L\) components is the best \(L\)-dimensional approximation in the squared-error sense: the
mean squared error equals the sum of the discarded eigenvalues. The PCA features are uncorrelated (independent only for
Gaussian data, see [ICA](19_ica.md)), and projecting \(d=100\) features to 2 costs only two inner products per sample.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/pca"></div>

**Try this:**

1. Choose *almost a line*: the first component explains nearly everything, the reconstruction (red) is almost perfect.
2. Choose *almost round*: both eigenvalues are similar, and a small change of one sample turns the axes a lot.
3. Drag one sample far away. One outlier is enough to rotate the first principal axis.

*Slides: Dimensionality Reduction, Rank Reduced Linear Discriminant Analysis (cont.) (note on original PCA)*

## Three stripes: where PCA fails {#three-stripes}

The direction of largest variance can be the most useless one for classification. Three horizontal stripes with standard
deviation 4 along and 0.3 across, stacked 1.5 apart: the total variance is 16 along the stripes but only
\(0.09+1.5=1.59\) across. PCA keeps the horizontal axis, on which all three class means are 0. LDA uses the labels and keeps
the vertical axis. With \(K=3\) LDA could keep \(K-1=2\) directions; since the means lie on one line,
\(\boldsymbol\Sigma_{\text{inter}}\) has rank 1 and only one direction carries class information.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/stripes"></div>

**Try this:**

1. Reduce *σ along* below the spacing-based variance: at some point PCA switches to the vertical axis and agrees with LDA.
2. Set the spacing to 0: no direction separates the classes, the Fisher ratio is 0 everywhere.

*Slides: Three Stripes: Where PCA Fails*

## Random projections: Johnson–Lindenstrauss {#random-projections}

PCA and LDA *learn* the subspace from data. The **Johnson–Lindenstrauss lemma** says that even a *random* linear map
\(\mathbf\Phi\in\mathbb R^{k\times d}\) with entries \(\mathcal N(0,1/k)\) keeps all squared pairwise distances of \(m\) points
within a factor \(1\pm\epsilon\), for \(k\) of the order \(\epsilon^{-2}\log m\) -- independent of \(d\). For one pair the
distortion \(r=\|\mathbf\Phi\boldsymbol z\|_2^2/\|\boldsymbol z\|_2^2\) is distributed as \(\chi^2_k/k\): mean 1, variance
\(2/k\). A random projection uses no class information, but it is a cheap baseline.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/jl"></div>

**Try this:**

1. Compare \(k=10, 50, 250\): about 34 %, 69 % and 97.5 % of the pairs stay within ±20 % (legend of the slide).
2. Switch \(d\) between 100 and 3000. The histogram does not care.

*Slides: Geek Breaks "Can a random projection preserve all distances?", "How tightly do the distances concentrate?"*

## Application: the adidas_1 running shoe {#adidas}

The adidas_1 shoe measures the compression of its heel (1 kHz, 0.1 mm resolution) and adapts its cushioning with a motor.
The microcontroller has a 24 MHz clock and 8 kB of program memory, so the classifier must be tiny. LDA gives a linear rule,
\(\operatorname{sgn}(\boldsymbol\alpha^T\boldsymbol x+\alpha_0)\): \(d\) multiplications, \(d\) additions and one comparison.
Training happens offline; from 19 candidate features of the compression profile (distances between characteristic points,
width at half height, area, slopes) three were selected, and the hard/soft surface decision is a plane in that 3-D feature
space. (No demo: the [linear classifiers of chapter 06](06_discriminant_analysis.md) show the same decision rule.)

*Slides: The adidas_1: A Digital Revolution in Sports, System Overview, Classification Framework Requirements, Classification
System: Computed Features, LDA Classifier Visualization*

## Application: statistical shape models {#shape-models}

A shape with \(n\) surface points \(\boldsymbol p_k\in\mathbb R^3\) is stacked into one shape vector
\(\boldsymbol x\in\mathbb R^{3n}\). The \(k\)-th entry must mean the same anatomical point in every shape
(**correspondence**). A PCA of \(m\) training shapes gives the mean shape \(\bar{\boldsymbol x}\) and the modes
\(\boldsymbol e_i\); new plausible shapes are

\[
\boldsymbol x^*=\bar{\boldsymbol x}+\sum_{i=1}^l a_i\boldsymbol e_i ,
\]

with \(a_i\) typically within a few standard deviations \(\sqrt{\lambda_i}\). Active shape models segment organs such as the
kidney by searching only over these 10--20 parameters (plus position, rotation and scale) instead of all \(3n\) coordinates.
Eigenfaces and the sliders of game character editors work the same way.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/shape"></div>

**Try this:**

1. Move \(a_1\) from \(-3\) to \(+3\): the first mode makes the outline wider or narrower.
2. Find the mode that moves the top landmarks (the "bulge"). How much variance does it explain?

*Slides: Shape Modeling, Shape Modeling (cont.), Application of PCA: Segmentation*

## Least squares as a classifier {#linear-regression}

For two classes with \(y\in\{-1,+1\}\) we can fit \(\boldsymbol\theta=(\boldsymbol\alpha,\alpha_0)\) by least squares and
classify with \(y^*=\operatorname{sgn}(\boldsymbol\alpha^T\boldsymbol x+\alpha_0)\). With the rows \((\boldsymbol x_i^T,1)\) in
\(\mathbf X\in\mathbb R^{m\times(d+1)}\):

\[
\widehat{\boldsymbol\theta}=\operatorname*{argmin}_{\boldsymbol\theta}\|\mathbf X\boldsymbol\theta-\boldsymbol y\|_2^2
=(\mathbf X^T\mathbf X)^{-1}\mathbf X^T\boldsymbol y=\mathbf X^+\boldsymbol y .
\]

Least squares fits the *targets*, not the decisions: an output of 5 for \(y=+1\) costs \((5-1)^2=16\), so "too correct"
samples pull the line. Logistic regression and the SVM do not penalize confident correct outputs.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/ls-classifier"></div>

**Try this:**

1. Start with the ten samples: slope 0.444, zero crossing at 0, no errors.
2. Tick *add four easy samples*: the line flattens to \(0.081x-0.097\), the boundary moves to 1.19 and the sample at
   \(x=1\) is misclassified -- exactly the slide.

*Slides: Notes on Regression, Linear Regression (cont.), Least Squares as a Classifier: Fits Targets, Not Decisions*

## Ridge regression: adding λ to the diagonal {#ridge-regression}

Ridge regression penalizes the Euclidean length of the parameters:

\[
\widehat{\boldsymbol\theta}=\operatorname*{argmin}_{\boldsymbol\theta}\tfrac12\|\mathbf X\boldsymbol\theta-\boldsymbol y\|_2^2+\tfrac\lambda2\|\boldsymbol\theta\|_2^2
=(\mathbf X^T\mathbf X+\lambda\mathbf I)^{-1}\mathbf X^T\boldsymbol y .
\]

\(\lambda\mathbf I\) lifts every eigenvalue \(d_j^2\) of \(\mathbf X^T\mathbf X\) to \(d_j^2+\lambda\), so the matrix is always
invertible. Least squares divides by the eigenvalues: noise in a direction the data have hardly explored (small \(d_j^2\)) is
amplified enormously. With the SVD \(\mathbf X=\mathbf U\mathbf D\mathbf V^T\) the fitted values are
\(\hat{\boldsymbol y}=\sum_j\boldsymbol u_j f_j\boldsymbol u_j^T\boldsymbol y\) with \(f_j=d_j^2/(d_j^2+\lambda)\): ridge is a
*soft PCA* that fades out weak directions. In practice: standardize the inputs, centre them and do not penalize the intercept.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/ridge"></div>

**Try this:**

1. Set \(\lambda=0\): the least-squares estimates jump along the line \(\theta_1+\theta_2=2\), some as far as \((-2,4)\).
2. Set \(\lambda=1\): \(f_1\approx0.98\) (kept), \(f_2\approx0.1\) (suppressed); the blue estimates cluster around \((1,1)\).
3. Increase the thermometer noise: the two features become different, \(d_2^2\) grows and ridge is needed less.

*Slides: Ridge Regression, Ridge Regression (cont.), Geek Breaks "Adding λ to the diagonal (1/5)-(5/5)"*

## Ridge = MAP estimation {#ridge-map}

Assume \(y_i\sim\mathcal N(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0,\sigma^2)\) and independent priors
\(\alpha_j\sim\mathcal N(0,\tau^2)\). Taking the logarithm of prior times likelihood and dropping constants gives

\[
\operatorname*{argmax}_{\boldsymbol\alpha}p(\boldsymbol\alpha\,|\,S)=\operatorname*{argmin}_{\boldsymbol\alpha}
\Big\{\frac{\sigma^2}{\tau^2}\sum_j\alpha_j^2+\sum_i(y_i-\boldsymbol\alpha^T\boldsymbol x_i-\alpha_0)^2\Big\} .
\]

The ridge estimate is the mode of the posterior with \(\lambda=\sigma^2/\tau^2\). Here \(\lambda\) is not a Lagrange multiplier:
it is fixed by the noise and the prior. Noisy data or a narrow prior shrink more; a flat prior gives back least squares.

<div class="pr-demo" data-demo="07_discriminant_analysis_2/shrinkage"></div>

**Try this:**

1. Compare with the slide: \(\hat\alpha=0.984\) at \(\lambda=0\), \(0.876\) at 1, \(0.789\) at 2, \(0.440\) at 10, \(0.137\) at 50.
2. Watch the middle plot: the posterior (blue) always lies between prior (green) and likelihood (orange). Does it ever reach 0?

*Slides: Ridge Regression (cont.) (statistical approach), Ridge = MAP: The Shrinkage Path*

## Lasso {#lasso}

The lasso keeps the \(L_2\) residual but uses the \(L_1\) norm as regularizer:

\[
\widehat{\boldsymbol\theta}=\operatorname*{argmin}_{\boldsymbol\theta}\tfrac12\|\mathbf X\boldsymbol\theta-\boldsymbol y\|_2^2+\lambda\|\boldsymbol\theta\|_1 .
\]

In contrast to ridge it sets many coefficients *exactly* to zero (sparse solutions, feature selection). Why -- unit balls with
corners, soft thresholding, the Laplace prior -- is shown with demos in [chapter 08, Norms](08_norms.md#ridge-lasso-balls).

*Slides: Lasso, Lessons Learned*

## Check your understanding

??? question "What is the difference between PCA and LDA?"
    PCA uses no labels and keeps the directions of largest total variance. LDA uses the labels and keeps the directions in
    which the class means are far apart relative to the within-class spread. The three stripes show that both can disagree
    completely.

??? question "How can PCA and LDA be combined to reduce to L ≤ K−1 dimensions?"
    Sphere the data with the within-class covariance (step 1 of LDA), then do a PCA of the \(K\) transformed centroids and keep
    the \(L\) leading eigenvectors.

??? question "Why is the Fisher direction not simply the mean difference?"
    \(J\) divides by the projected within-class spread. \(\mathbf S_\mathsf{W}^{-1}\) turns the mean difference towards the
    directions in which the classes are thin; there the classes overlap less even if the means are closer.

??? question "Why can the Lagrange multiplier of the PCA problem be read as the spread?"
    At the optimum \(\boldsymbol\Sigma\boldsymbol r=\lambda\boldsymbol r\); multiplying by \(\boldsymbol r^T\) and using
    \(\boldsymbol r^T\boldsymbol r=1\) gives \(\boldsymbol r^T\boldsymbol\Sigma\boldsymbol r=\lambda\).

??? question "Write down an objective function for linear regression and its solution."
    \(\|\mathbf X\boldsymbol\theta-\boldsymbol y\|_2^2\), minimized by \(\widehat{\boldsymbol\theta}=(\mathbf X^T\mathbf X)^{-1}\mathbf X^T\boldsymbol y\)
    if the columns of \(\mathbf X\) are linearly independent. With ridge: \((\mathbf X^T\mathbf X+\lambda\mathbf I)^{-1}\mathbf X^T\boldsymbol y\).

??? question "What happens if we replace the L2 norm by another norm?"
    The solution changes: \(L_1\) is robust to outliers (residual) or produces sparse parameters (regularizer), \(L_\infty\)
    minimizes the worst residual. See [chapter 08](08_norms.md).
