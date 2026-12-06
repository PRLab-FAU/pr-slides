# 06 · Discriminant Analysis I

<div class="slide-links" markdown>
[Slides (PDF)](../slides/06_discriminant_analysis.pdf){ .btn } [Slides (PowerPoint)](../slides/06_discriminant_analysis.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Discriminant analysis is generative: model \(p(y)\) and \(p(\boldsymbol x|y)\), get the posterior by Bayes' rule.
    - A Gaussian classifier compares Mahalanobis distances: \(-\log p(\boldsymbol x|y)=\frac12 d_y^2+\text{const}\).
    - Class-wise covariances give quadratic, one shared covariance gives linear boundaries; \(\mathbf\Sigma=\mathbf I\) is the nearest-mean classifier.
    - Whitening \(\phi(\boldsymbol x)=\mathbf D^{-\frac12}\mathbf U^T\boldsymbol x\) with \(\mathbf\Sigma=\mathbf U\mathbf D\mathbf U^T\) turns Mahalanobis into Euclidean distance.
    - LDA whitens with the pooled covariance and assigns the nearest transformed class mean; \(K\) classes need only \(K-1\) dimensions.

## Generative and discriminative modelling {#generative-discriminative}

Discriminant analysis models how each class generates its data -- the class-conditional densities \(p(\boldsymbol x|y)\) and
the priors \(p(y)\) -- and obtains the posterior and with it the decision boundary from Bayes' rule:

\[
p(y|\boldsymbol x) = \frac{p(y)\,p(\boldsymbol x|y)}{\sum_{y'} p(y')\,p(\boldsymbol x|y')}.
\]

Discriminative methods such as logistic regression model \(p(y|\boldsymbol x)\), i.e. only the boundary, directly. Bayes' rule
always leads from the generative to the discriminative description. For two 1-D Gaussians with equal variances the
posterior is exactly a logistic sigmoid of a linear function of \(x\).

<div class="pr-demo" data-demo="06_discriminant_analysis/generative"></div>

**Try this:**

1. Slide setting (means \(\pm1\), \(\sigma=0.8\), equal priors): the boundary is at \(x=0\) where the two curves intersect, and
   \(p(y=2|x)=\operatorname{sigmoid}(3.125x)\).
2. Lower the prior \(p(y=1)\): the blue curve shrinks and the boundary moves towards class 1.
3. Make \(\sigma_1\ne\sigma_2\): the log-odds become quadratic and a second boundary appears on the far side of the narrower class, where the wide class wins again.

*Slides: Discriminant Analysis, Discriminant Analysis (cont.)*

## The Gaussian classifier is a distance classifier {#mahalanobis}

The Bayes classifier is called **Gaussian** if every class density is a multivariate normal distribution,
\(p(\boldsymbol x|y)=\mathcal N(\boldsymbol x;\boldsymbol\mu_y,\mathbf\Sigma_y)=\frac{1}{\sqrt{\det 2\pi\mathbf\Sigma_y}}\,
e^{-\frac12(\boldsymbol x-\boldsymbol\mu_y)^T\mathbf\Sigma_y^{-1}(\boldsymbol x-\boldsymbol\mu_y)}\). Read it as an algorithm:
shift by the class mean, normalize the spread with \(\mathbf\Sigma_y^{-\frac12}\), take the squared length -- the squared
**Mahalanobis distance** \(d_y^2\) -- and map it to \((0,1]\) by \(e^{-\frac12 d_y^2}\). Backwards,

\[
-\log p(\boldsymbol x|y) = \tfrac12 d_y^2 + \tfrac12\log\det 2\pi\mathbf\Sigma_y :
\]

a negative log-likelihood is a distance. With one shared \(\mathbf\Sigma\) and equal priors the classifier picks the class with
the smallest Mahalanobis distance; with \(\mathbf\Sigma=\mathbf I\) it is the nearest-mean (prototype) classifier with the
Euclidean distance. The two can disagree.

<div class="pr-demo" data-demo="06_discriminant_analysis/mahalanobis"></div>

**Try this:**

1. Start values = the slide: Euclid 2.33 / 1.77 says class 1, Mahalanobis 1.17 / 3.45 says class 0 -- \(\boldsymbol x\) lies
   along the long axis of class 0.
2. Look at the right plot: after whitening the ellipses are circles and the black (Mahalanobis) boundary is the Euclidean
   bisector of the transformed means.
3. Set *σ long = σ short*: the covariance is a multiple of \(\mathbf I\) and both boundaries coincide.

*Slides: Gaussian Classifier, The Gaussian Is an Algorithm, Gaussian Classifier (cont.) (Mahalanobis distance, nearest
neighbor), Euclid or Mahalanobis?*

## Covariance structure decides the boundary {#covariance-structure}

The models differ only in the structure of the covariance matrix: \(\mathbf\Sigma=\mathbf I\) gives circles of equal size (nearest
mean), a diagonal \(\mathbf\Sigma\) gives axis-aligned ellipses (naïve Bayes), a full \(\mathbf\Sigma\) arbitrary tilted ellipses. And
there is a second choice: if **one** \(\mathbf\Sigma\) is shared by all classes, the quadratic terms
\(\boldsymbol x^T\mathbf\Sigma^{-1}\boldsymbol x\) are the same for every class and cancel -- the boundaries are **linear**; with
class-wise \(\mathbf\Sigma_y\) they are **quadratic**.

<div class="pr-demo" data-demo="06_discriminant_analysis/covariance-structure"></div>

**Try this:**

1. Switch between *one Σ* and *class-wise Σ_y* with the full structure: straight vs. curved boundaries.
2. Choose *identity*: the boundaries are the perpendicular bisectors between the class means.
3. Reduce the samples per class to 5 and press *New data* several times: the class-wise full model changes most -- it has the
   most parameters.

*Slides: Gaussian Classifier (cont.) (facts about Gaussian classifiers, same model -- different structure of the
covariance matrix)*

## Regularized covariance matrices {#regularized-covariance}

A compromise between linear and quadratic boundaries blends each class covariance with the joint covariance
\(\mathbf\Sigma\):

\[
\mathbf\Sigma_y(\alpha) = \alpha\,\mathbf\Sigma_y + (1-\alpha)\,\mathbf\Sigma, \qquad \alpha\in[0,1].
\]

\(\alpha=0\) is the shared covariance (linear boundary), \(\alpha=1\) the fully class-wise one; in between, \(\alpha\) tunes the
curvature. \(\alpha\) is a modelling choice (a hyperparameter, typically chosen by cross-validation) that trades bias against
variance.

<div class="pr-demo" data-demo="06_discriminant_analysis/regularized"></div>

**Try this:** move \(\alpha\) from 0 to 1 and watch the black boundary run through the four gray curves of the slide. Then drag
the orange mean far away: the curvature matters less when the classes are well separated.

*Slides: Gaussian Classifier (cont.) (from linear to quadratic decision boundaries)*

## Geek Break: the SVD -- rotate, scale, rotate {#svd}

Every matrix maps the unit circle to an ellipse. The singular value decomposition \(\mathbf A=\mathbf U\mathbf D\mathbf V^T\) names
it: \(\mathbf V^T\) rotates the input directions \(\boldsymbol v_j\) onto the axes, the diagonal \(\mathbf D\) stretches by the
singular values \(d_{1,1}\ge d_{2,2}\ge 0\), \(\mathbf U\) rotates onto the output directions \(\boldsymbol u_j\):
\(\mathbf A\boldsymbol v_j=d_{j,j}\boldsymbol u_j\). For a symmetric positive semidefinite matrix such as a covariance,
\(\mathbf V=\mathbf U\): the \(\boldsymbol u_j\) are eigenvectors, \(d_{j,j}\) the variances along them. In practice:
`numpy.linalg.svd` or `numpy.linalg.eigh`, about \(d^3\) operations, once per training.

<div class="pr-demo" data-demo="06_discriminant_analysis/svd"></div>

**Try this:**

1. Step through the stages for the matrix of the slide: rotate by \(-45.8^\circ\), stretch by 2.11 and 0.81, rotate by
   \(+39.8^\circ\). Note \(\det\mathbf A=1.7=2.11\cdot0.81\).
2. Press \(\mathbf\Sigma=[[2,1],[1,2]]\): \(\mathbf U=\mathbf V\), eigenvalues 3 and 1 along \((1,1)\) and \((1,-1)\).
3. Make the second row a multiple of the first: \(d_{2,2}=0\), the circle collapses to a line and \(\det\mathbf A=0\).

*Slides: The SVD (1/4)--(4/4)*

## Feature transform: whitening {#feature-transform}

Can we transform the features so that a class has identity covariance? Decompose
\(\mathbf\Sigma=\mathbf U\mathbf D\mathbf U^T=(\mathbf U\mathbf D^{\frac12})\,\mathbf I\,(\mathbf U\mathbf D^{\frac12})^T\). Then
\(\det\mathbf\Sigma=\prod_i d_{i,i}\) and \(\mathbf\Sigma^{-1}=\mathbf U\mathbf D^{-1}\mathbf U^T\) come for free, and the exponent of the
Gaussian becomes a squared Euclidean distance of transformed vectors:

\[
(\boldsymbol x-\boldsymbol\mu)^T\mathbf\Sigma^{-1}(\boldsymbol x-\boldsymbol\mu) = \|\phi(\boldsymbol x)-\phi(\boldsymbol\mu)\|_2^2,
\qquad \phi(\boldsymbol x) = \mathbf D^{-\frac12}\mathbf U^T\boldsymbol x.
\]

\(\phi\) first **rotates** the principal axes onto the coordinate axes (\(\mathbf U^T\), covariance \(\mathbf D\)) and then
**scales** every axis to unit variance (\(\mathbf D^{-\frac12}\), covariance \(\mathbf I\)). \(\mathbf D^{-\frac12}\) needs all
\(d_{i,i}>0\), i.e. \(\mathbf\Sigma\) positive definite -- which fails for \(m\le d\) samples. The catch of the class-wise transform
\(\phi_y\): it depends on the class, so every class hypothesis needs its own transform.

<div class="pr-demo" data-demo="06_discriminant_analysis/whitening"></div>

**Try this:** press *Next step* twice and read the sample covariance: first it becomes diagonal (\(\mathbf D\)), then exactly the
identity. Make *σ short* very small: \(d_{2,2}\) approaches 0 and the scaling factor \(1/\sqrt{d_{2,2}}\) explodes.

*Slides: Feature Transform, Feature Transform (cont.) (all five slides)*

## Geek Break: linear maps of Gaussians {#linear-maps}

Why is \(\phi(\boldsymbol x)\) again Gaussian? Probability is conserved. In 1-D, stretching by \(a\) makes every interval \(|a|\)
times wider, so the density must be \(|a|\) times lower: \(p'(x')=\frac{1}{|a|}p(x'/a)\), and \(x'=ax\sim\mathcal N(0,a^2)\). In
\(d\) dimensions the volume factor is \(|\det\mathbf A|\), and inserting the Gaussian gives

\[
\boldsymbol x' = \mathbf A\boldsymbol x \sim \mathcal N(\mathbf A\boldsymbol\mu,\ \mathbf A\mathbf\Sigma\mathbf A^T);
\qquad \mathbf A = \mathbf D^{-\frac12}\mathbf U^T:\ \mathbf A\mathbf\Sigma\mathbf A^T = \mathbf I.
\]

<div class="pr-demo" data-demo="06_discriminant_analysis/linear-map"></div>

**Try this:** with \(a=2\) both shaded areas hold 0.150 and the peak drops from 0.399 to 0.199 (slide). Try \(a<1\): the
interval shrinks and the density grows.

*Slides: Linear maps of Gaussians (1/3)--(3/3)*

## Linear discriminant analysis {#lda}

LDA avoids the class-dependent transform by using **one** covariance for all classes:

1. ML estimate of the joint (pooled within-class) covariance
   \(\widehat{\mathbf\Sigma}=\frac1m\sum_{i=1}^m(\boldsymbol x_i-\boldsymbol\mu_{y_i})(\boldsymbol x_i-\boldsymbol\mu_{y_i})^T\) -- each
   sample is centred with the mean of *its own* class;
2. \(\widehat{\mathbf\Sigma}=\mathbf U\mathbf D\mathbf U^T\);
3. \(\phi(\boldsymbol x)=\mathbf D^{-\frac12}\mathbf U^T\boldsymbol x\) for all classes;
4. transformed means \(\boldsymbol\mu'_y=\phi(\boldsymbol\mu_y)\).

In the sphered space every class has identity covariance and the decision rule is

\[
y^* = \operatorname{argmin}_y \Big\{ \tfrac12\|\phi(\boldsymbol x)-\phi(\boldsymbol\mu_y)\|_2^2 - \log p(y) \Big\},
\]

nearest transformed class mean, with a bonus for classes with a large prior. For two classes, expanding the distances
leaves a linear threshold on the projection onto the line between the centroids:
\(\phi(\boldsymbol x)^T(\boldsymbol\mu'_1-\boldsymbol\mu'_0)\) vs. \(\frac12(\|\boldsymbol\mu'_1\|^2-\|\boldsymbol\mu'_0\|^2)+\log\frac{p(0)}{p(1)}\).
Moving \(\phi(\boldsymbol x)\) parallel to the boundary changes nothing: **one dimension suffices**.

<div class="pr-demo" data-demo="06_discriminant_analysis/lda"></div>

**Try this:**

1. Drag the star along the black boundary in the right plot: its red projection stays at the same point.
2. Move the prior slider: the boundary shifts along the line between the centroids, in both plots.
3. Drag a class mean in the left plot: the boundary in the original space tilts, in the sphered space it is always the
   perpendicular bisector (for equal priors).

*Slides: Linear Discriminant Analysis, Linear Discriminant Analysis (cont.) (decision rule, conclusions, nearest neighbor
for two classes, decision rule for two classes, only the projection onto the line between the centroids matters)*

## K classes need K − 1 dimensions {#k-minus-1}

\(K\) centroids span an affine subspace of at most \(K-1\) dimensions (two points a line, three a plane). Split
\(\boldsymbol x'=\boldsymbol x'_\parallel+\boldsymbol x'_\perp\). By Pythagoras
\(\|\boldsymbol x'-\boldsymbol\mu'_j\|^2=\|\boldsymbol x'_\parallel-\boldsymbol\mu'_j\|^2+\|\boldsymbol x'_\perp\|^2\), and the last
term is the same for every class: the remaining \(d-K+1\) dimensions do not affect the decision.

<div class="pr-demo" data-demo="06_discriminant_analysis/k-minus-1"></div>

**Try this:** move the height slider: all three distances in \(\mathbb R^3\) change by the same \(h^2\) and the class stays the
same. Only dragging the red projection inside the plane changes the decision.

*Slides: Linear Discriminant Analysis (cont.) (K classes, centroids span a (K−1)-dimensional subspace), Linear
Discriminant Analysis (cont.) (objective: higher or lower dimension?)*

## Geek Break: lift, then compress {#lift-compress}

Should we map features to more (\(k>d\)) or fewer (\(k<d\)) dimensions? Both can help. **Lifting** can make classes linearly
separable: 1-D class A near 0 and class B on both sides cannot be split by one threshold, but after
\(\phi(x)=(x,x^2)^T\) the straight line \(x^2=1.6\) does it. The price is the curse of dimensionality: with 10 bins per
feature, \(k\) features give \(10^k\) cells to fill with training samples. **Compressing** afterwards is free for the
nearest-centroid decision: no matter how many lifted features, \(K\) classes need only \(K-1\) directions (50 classes: 49) --
the idea behind kernel methods, and small enough for embedded devices such as hearing aids.

<div class="pr-demo" data-demo="06_discriminant_analysis/lift"></div>

**Try this:** switch *lift* off and on, then move the threshold \(t\): every \(t\) between the largest \(x^2\) of class A and the
smallest of class B separates perfectly. Raise \(k\) to see how fast the number of cells explodes.

*Slides: Lift, then compress (1/2) Lifting separates, Lift, then compress (2/2) Only K−1 directions matter*

## Check your understanding

??? question "What is a Gaussian classifier, and why is it a distance classifier?"
    The Bayes classifier with Gaussian class densities \(\mathcal N(\boldsymbol x;\boldsymbol\mu_y,\mathbf\Sigma_y)\). Its negative
    log-likelihood is \(\frac12 d_y^2\) plus a class constant, with the Mahalanobis distance \(d_y\); for a shared covariance and
    equal priors it picks the class with the smallest Mahalanobis distance.

??? question "When is the decision boundary linear, when quadratic?"
    Linear if all classes share one covariance matrix (the term \(\boldsymbol x^T\mathbf\Sigma^{-1}\boldsymbol x\) cancels), quadratic
    for class-wise covariances. Regularized covariances \(\alpha\mathbf\Sigma_y+(1-\alpha)\mathbf\Sigma\) interpolate.

??? question "What does the whitening transform do, and when does it exist?"
    \(\phi(\boldsymbol x)=\mathbf D^{-\frac12}\mathbf U^T\boldsymbol x\) rotates the principal axes onto the coordinate axes and scales
    them to unit variance, so the covariance becomes \(\mathbf I\) and Mahalanobis distance becomes Euclidean distance. It needs
    \(\mathbf\Sigma\) positive definite (all \(d_{i,i}>0\)).

??? question "Why does LDA use the pooled covariance and the class means to centre the samples?"
    One shared covariance gives one transform for all classes, so all classes live in the same sphered space. Centring with
    the class mean measures the spread *within* the classes; the global mean would mix in the separation between them.

??? question "What is the dimensionality of the LDA subspace for K classes?"
    At most \(K-1\) (and at most \(d\)): the centroids span this subspace, and all orthogonal coordinates add the same amount to
    every squared distance.
