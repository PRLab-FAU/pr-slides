# 19 · Independent Component Analysis

<div class="slide-links" markdown>
[Slides (PDF)](../slides/19_ica.pdf){ .btn } [Slides (PowerPoint)](../slides/19_ica.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - ICA recovers hidden sources \(\boldsymbol s\) from linear mixtures \(\boldsymbol x = \mathbf A\boldsymbol s\) when neither \(\mathbf A\) nor \(\boldsymbol s\) is known.
    - Whitening removes all correlations and leaves only an unknown rotation -- one angle in 2-D, \(n(n-1)/2\) in general.
    - Gaussian sources look the same under every rotation; at most one source may be Gaussian. Non-Gaussianity is the signal ICA uses.
    - By the central limit theorem, mixtures are *more* Gaussian than the sources, so ICA maximizes the non-Gaussianity of \(\boldsymbol w^T\boldsymbol x\).
    - Kurtosis, negentropy and mutual information all measure non-Gaussianity; FastICA finds the maximum by a fixed-point iteration.

## The cocktail-party problem {#cocktail-party}

Two microphones in a room record two different weighted sums of two speakers:
\(x_1(t) = a_{11}s_1(t) + a_{12}s_2(t)\), \(x_2(t) = a_{21}s_1(t) + a_{22}s_2(t)\). The weights \(a_{ij}\) depend on the
distances between microphones and speakers. If we knew them, we would just solve two linear equations per time point.
But we know only \(x_1\) and \(x_2\) -- this is *blind source separation*. The same problem appears with images (MRI,
fMRI), with EEG/MEG recordings, where every sensor picks up brain activity *and* artifacts, and in feature extraction.

The surprising result: the only statistical assumption needed is that the sources are **independent** at every time
point (plus non-Gaussianity, see below). The time structure is not used at all.

<div class="pr-demo" data-demo="19_ica/mixing"></div>

**Try this:**

1. Switch between *known A⁻¹* and *ICA (blind)*. ICA never sees \(\mathbf A\), yet the bottom row matches the sources --
   look at \(\mathbf W\mathbf A\): one entry per row is \(\pm 1\), the other almost \(0\). The order and the sign may differ
   (see [ambiguities](#ambiguities)).
2. Make the two rows of \(\mathbf A\) proportional (e.g. \(a_{11}=a_{21}=1\), \(a_{12}=a_{22}=0.6\)): both microphones hear the
   same mixture and no method can separate the sources.

*Slides: Cocktail-Party Problem, Separate Natural Images, MEG: Recovery of Brain Activity, Common Framework*

## The latent variable model {#latent-variables}

Drop the time index and treat each mixture \(x_i\) and each source \(s_j\) as a random variable; the time samples are
draws of them. Then

\[
x_i = \sum_{j} a_{ij}s_j, \qquad \boldsymbol x = \mathbf A\boldsymbol s ,
\]

with a constant *mixing matrix* \(\mathbf A\) and latent, independent components \(s_j\). Both \(\mathbf A\) and
\(\boldsymbol s\) must be estimated from samples of \(\boldsymbol x\) alone. This is the structure of factor analysis; the
difference lies in the assumption about the latent variables: independent and non-Gaussian instead of Gaussian.

*Slides: Latent Variables and Factor Analysis*

## First approach: decorrelation by whitening {#whitening}

For zero-mean data with covariance \(\mathbf\Sigma = E\{\boldsymbol x\boldsymbol x^T\} = \mathbf U\mathbf D\mathbf U^T\), the
*whitening transform* (known from Discriminant Analysis I)

\[
\tilde{\boldsymbol x} = \mathbf D^{-\frac12}\mathbf U^T\boldsymbol x
\]

rotates into the eigenvector basis and divides each axis by its standard deviation. The result is uncorrelated with unit
variance: \(E\{\tilde{\boldsymbol x}\tilde{\boldsymbol x}^T\} = \mathbf I\). But this is **not** the answer: for any
rotation \(\mathbf R\), the data \(\mathbf R\tilde{\boldsymbol x}\) are just as white. Second-order statistics cannot
distinguish between all these rotated versions.

Still, whitening is the standard first step of ICA. It turns the mixing matrix into an *orthogonal* matrix
\(\tilde{\mathbf A} = \mathbf D^{-\frac12}\mathbf U^T\mathbf A\) (because \(E\{\boldsymbol s\boldsymbol s^T\} = \mathbf I\)), and
an orthogonal \(n\times n\) matrix has only \(n(n-1)/2\) degrees of freedom instead of \(n^2\): roughly half of the problem
is solved. The running example of the slides uses \(\mathbf A = \begin{pmatrix}2&3\\2&1\end{pmatrix}\) with
\(\mathbf\Sigma = \mathbf A\mathbf A^T = \begin{pmatrix}13&7\\7&5\end{pmatrix}\) (eigenvalues \(0.938\) and \(17.06\)); after
whitening \(\tilde{\mathbf A}\) is a rotation by about \(-138.6^\circ\).

<div class="pr-demo" data-demo="19_ica/whitening"></div>

**Try this:**

1. Step from *sources* to *mixtures*: the square becomes a parallelogram whose edges point along the columns of
   \(\mathbf A\). Then *rotate* and *scale*: the parallelogram turns back into a square -- a rotated one.
2. In step 5, move \(\varphi\). The covariance stays \(\mathbf I\) for every angle, but the square visibly tilts: only
   higher-order statistics see the rotation.

*Slides: First Approach: Decorrelation, Whitening Transform, Illustration of ICA, ICA Pipeline: Degrees of Freedom*

## Second approach: independence, and why Gaussians fail {#independence}

Uncorrelatedness only fixes the second-order cross-moments. Independence, \(p(y_1,y_2) = p(y_1)\,p(y_2)\), fixes all of them:
for *any* functions \(h_1, h_2\)

\[
E\{h_1(y_1)\,h_2(y_2)\} = E\{h_1(y_1)\}\,E\{h_2(y_2)\}.
\]

With \(h_1 = h_2 = (\cdot)^2\) this gives a test for dependence. Rotate two independent unit-variance sources with kurtosis
\(\kappa\) by an angle \(\theta\): the outputs stay uncorrelated, but

\[
E\{y_1^2y_2^2\} - E\{y_1^2\}E\{y_2^2\} = \tfrac{\kappa}{2}\sin^2(2\theta),
\]

which is zero only at \(0^\circ\) and \(90^\circ\) -- the true axes -- *unless* \(\kappa = 0\). For the uniform square rotated
by \(45^\circ\) (a diamond) the value is \(0.4 - 1 = -0.6\): uncorrelated, yet dependent. The whitened Gaussian density
\((2\pi)^{-n/2}\exp(-\tfrac12\tilde{\boldsymbol x}^T\tilde{\boldsymbol x})\) only depends on the length of
\(\tilde{\boldsymbol x}\), and rotations keep lengths: every rotation looks independent. The Darmois--Skitovich theorem makes
this exact; ICA is identifiable up to scale and order if **at most one** source is Gaussian.

<div class="pr-demo" data-demo="19_ica/rotation"></div>

**Try this:**

1. Uniform sources, \(\theta = 45^\circ\): \(E\{y_1y_2\} = 0\), but the dependence test gives \(-0.6\) -- compare with the slide
   *Uncorrelated but Dependent*. The histogram of \(y_1\) is a triangle, much closer to the bell than the flat source.
2. Choose *Gaussian*: the cloud is round for every \(\theta\), both curves are flat at zero -- the axes cannot be found.
3. Choose *s₁ uniform, s₂ Gaussian*: the curves still have their extrema at the true axes. One Gaussian source is fine.

*Slides: Second Approach: Independence, Rotation: Gaussian vs. Uniform, Geek Break "Gaussian sources (1/3)--(3/3)",
Uncorrelated but Dependent*

## Ambiguities of ICA {#ambiguities}

The ICA model assumes independent sources, at most one of them Gaussian, and (for simplicity) a square \(\mathbf A\). Writing
\(\boldsymbol x = \sum_i \boldsymbol a_i s_i\) with the columns \(\boldsymbol a_i\) of \(\mathbf A\) shows two ambiguities
that no algorithm can resolve:

- **Scale and sign:** multiplying \(s_i\) by a constant and dividing \(\boldsymbol a_i\) by it changes nothing. We fix the
  variances to one by convention; the sign remains open (an inverted audio signal sounds the same).
- **Order:** with a permutation matrix \(\mathbf P\), \(\boldsymbol x = (\mathbf A\mathbf P)(\mathbf P^{-1}\boldsymbol s)\) is an
  equally valid model with the sources in a different order.

In the [cocktail-party demo](#cocktail-party), the ICA estimate \(\mathbf W\mathbf A\) is therefore a signed permutation
matrix, not the identity.

*Slides: Basic Properties, Ambiguities of ICA*

## The principle: mixtures are more Gaussian {#principle}

If we knew \(\mathbf A\), a row \(\boldsymbol w^T\) of \(\mathbf A^{-1}\) would give one source: \(y = \boldsymbol w^T\boldsymbol x = s_i\).
With \(\boldsymbol z = \mathbf A^T\boldsymbol w\) we have \(y = \boldsymbol z^T\boldsymbol s\), a weighted sum of independent
sources. By the **central limit theorem**, sums of independent variables tend towards a Gaussian, so \(y\) is least
Gaussian when \(\boldsymbol z\) has a single non-zero entry, i.e. when \(y\) equals one source. Key principle of ICA:

> Maximizing the non-Gaussianity of \(\boldsymbol w^T\boldsymbol x\) yields the independent components.

For the normalized sum of \(k\) unit-variance uniform sources, the kurtosis is \(\operatorname{kurt}(s)/k\): \(-1.2\),
\(-0.6\), \(-0.4\), ... and \(0\) for the Gaussian.

<div class="pr-demo" data-demo="19_ica/clt"></div>

**Try this:** increase \(k\) from 1 to 3 for uniform sources: box, triangle, bell -- and compare the kurtosis with
\(-1.2/k\). Then take the skewed exponential source: \(\kappa_3\) shrinks like \(1/\sqrt k\), more slowly than \(\kappa_4\).

*Slides: Basic Principle of ICA, The Central Limit Theorem at Work, Basic Principle of ICA (cont.), Geek Break "Why kurtosis
adds up (3/3)"*

## The Gaussian is the most random distribution {#max-entropy}

Why should "least Gaussian" mean "most interesting"? The randomness of a continuous variable is measured by the
*differential entropy*

\[
H(p) = -\int p(x)\log p(x)\,\mathrm dx .
\]

**Theorem:** among all densities with the same mean and variance, the Gaussian has the largest entropy. The proof maximizes
\(H\) under the moment constraints \(\int p(x)r_i(x)\,\mathrm dx = M_i\) with Lagrange multipliers; the solution is
\(p(x) = \exp(-1 + \sum_i\lambda_i r_i(x))\), and with the constraints for normalization, mean and variance the exponent is a
quadratic -- the Gaussian. So the Gaussian is the least informative density, and directions that look least like it
reveal the most structure. Unlike the discrete entropy, \(H\) can be negative and changes with scaling; that is why we
always compare at unit variance.

<div class="pr-demo" data-demo="19_ica/entropy"></div>

**Try this:**

1. Press *Laplace* and *uniform*: both sit below the Gaussian ceiling, with negentropies \(J = 0.072\) and \(0.177\) as on
   the slide *The Gaussian Ceiling*.
2. Watch the sign of the kurtosis: supergaussian (spiky, \(\beta < 2\)) gives \(\operatorname{kurt} > 0\), subgaussian
   (flat, \(\beta > 2\)) gives \(\operatorname{kurt} < 0\). Negentropy is positive for both.

*Slides: Basic Principle of ICA (cont.), Importance of Non-Gaussianity, Importance of Non-Gaussianity (cont.)*

## The ICA estimation algorithm {#estimation}

The basic algorithm: centre the data, whiten them, then find one direction after the other. For \(i = 1,\dots,n\) start with
a random \(\boldsymbol w_i\) and maximize the non-Gaussianity of \(\boldsymbol w_i^T\tilde{\boldsymbol x}\) subject to
\(\|\boldsymbol w_i\| = 1\) (keeps the variance at one) and \(\boldsymbol w_j^T\boldsymbol w_i = 0\) for \(j < i\) (prevents
finding the same source twice). The rows \(\boldsymbol w_i^T\) form \(\mathbf W\), and \(\hat{\boldsymbol s} = \mathbf W\tilde{\boldsymbol x}\).
This is closely related to *projection pursuit* (Friedman and Tukey, 1974), which searches for "interesting", i.e.
non-Gaussian, projections of data.

*Slides: ICA Estimation Algorithm, ICA Estimation Algorithm (cont.)*

## Kurtosis {#kurtosis}

The classical measure of non-Gaussianity is the fourth-order cumulant

\[
\operatorname{kurt}(y) = E\{y^4\} - 3\,(E\{y^2\})^2 = E\{y^4\} - 3 \quad\text{(unit variance)}.
\]

It is zero for a Gaussian (fourth moment \(3\sigma^4\)), negative for subgaussian densities (uniform: \(-1.2\)) and positive
for supergaussian ones (Laplace: \(+3\)); as a measure one uses \(|\operatorname{kurt}|\) or \(\operatorname{kurt}^2\). For
independent \(y_1, y_2\) it is additive, \(\operatorname{kurt}(y_1+y_2) = \operatorname{kurt}(y_1)+\operatorname{kurt}(y_2)\), and
\(\operatorname{kurt}(\alpha y) = \alpha^4\operatorname{kurt}(y)\) -- the \(-3\) removes exactly the cross term
\(6\sigma_1^2\sigma_2^2\). In 2-D with \(y = z_1s_1 + z_2s_2\) and \(z_1^2+z_2^2 = 1\):

\[
|\operatorname{kurt}(y)| = |z_1^4\operatorname{kurt}(s_1) + z_2^4\operatorname{kurt}(s_2)| ,
\]

whose maxima on the unit circle lie at the sparse points \(\boldsymbol z = (\pm1, 0)\), \((0,\pm1)\): \(y = \pm s_i\). The
blue curve in the [rotation demo](#independence) is exactly this function of the angle.

*Slides: Measures of Non-Gaussianity, Kurtosis, Geek Break "Why kurtosis adds up (1/3)--(2/3)", Kurtosis (cont.)*

## Maximizing the kurtosis in practice: FastICA {#fastica}

Gradient ascent on \(|\operatorname{kurt}(\boldsymbol w^T\tilde{\boldsymbol x})|\) uses
\(\nabla_{\boldsymbol w}E\{(\boldsymbol w^T\tilde{\boldsymbol x})^4\} = 4E\{\tilde{\boldsymbol x}(\boldsymbol w^T\tilde{\boldsymbol x})^3\}\):
step \(\boldsymbol w \leftarrow \boldsymbol w \pm \eta\,4E\{\tilde{\boldsymbol x}y^3\}\), then normalize. The step size
\(\eta\) is guesswork. At the optimum the gradient points along \(\boldsymbol w\), which gives the **fixed-point iteration**

\[
\boldsymbol w \leftarrow E\{\tilde{\boldsymbol x}\,(\boldsymbol w^T\tilde{\boldsymbol x})^3\} - 3\boldsymbol w, \qquad
\boldsymbol w \leftarrow \boldsymbol w/\|\boldsymbol w\| .
\]

In source coordinates it reads \(z_k \leftarrow \kappa_k z_k^3\): the ratio of the components is *cubed* in every step --
cubic convergence without any \(\eta\). General FastICA replaces \(u^3\) by the derivative \(g\) of a contrast \(G\), e.g.
\(g = \tanh\): \(\boldsymbol w \leftarrow E\{\tilde{\boldsymbol x}g(y)\} - E\{g'(y)\}\boldsymbol w\), a Newton step.

<div class="pr-demo" data-demo="19_ica/fastica"></div>

**Try this:**

1. With exact expectations, compare *η = 0.05* (30°, 24.6°, 18.7°, ... 0.54° after 10 steps), *η = 0.2* (overshoots and
   ends at 45°, the worst direction) and the *fixed point* (30°, 10.9°, 0.41°, 2·10⁻⁵°) -- the numbers of the Geek Break.
2. Choose *m = 1000* samples and tick *add one outlier*. The kurtosis-based fixed point now converges to the outlier
   (45°); the tanh version still finds the source axis.

*Slides: Kurtosis (cont.), Geek Break "Skipping the learning rate (1/3)--(3/3)", Kurtosis (cont.) -- drawbacks*

## Negentropy {#negentropy}

Since the Gaussian has the largest entropy at a given variance, the **negentropy**

\[
J(\boldsymbol y) = H(\boldsymbol y_{\text{Gauss}}) - H(\boldsymbol y) \ \ge 0
\]

is zero only for a Gaussian and measures the distance to it ([demo above](#max-entropy)). In theory it is the optimal
measure of non-Gaussianity, but it needs a density estimate. Robust approximations replace it by
\(J(y) \approx (E\{G(y)\} - E\{G(\nu)\})^2\), \(\nu\sim\mathcal N(0,1)\), with a slowly growing contrast such as
\(G = \log\cosh\). Kurtosis uses \(G = u^4/4\): a single outlier \(y = 10\) among 1000 samples adds \(10\) to the sample
\(E\{y^4\}\) -- more than the kurtosis of any of our sources -- while \(\log\cosh\) adds only about \(0.009\).

*Slides: Kurtosis (cont.) -- drawbacks, Negentropy, The Gaussian Ceiling, Negentropy (cont.), Why Kurtosis Hates Outliers*

## Mutual information {#mutual-information}

Instead of measuring the distance to the Gaussian, we can measure the dependence directly:

\[
\operatorname{MI}(\boldsymbol y) = \sum_{i=1}^n H(y_i) - H(\boldsymbol y) = D_{KL}\Big(p(\boldsymbol y)\,\Big\|\,\prod_i p(y_i)\Big) \ \ge 0 ,
\]

zero exactly for independent components. Read as code lengths, MI is the saving when the vector is encoded jointly instead
of component by component. For an invertible \(\boldsymbol y = \mathbf W\boldsymbol x\),
\(\operatorname{MI}(\boldsymbol y) = \sum_i H(y_i) - H(\boldsymbol x) - \log|\det\mathbf W|\); for uncorrelated unit-variance
\(y_i\) this becomes \(\operatorname{MI}(\boldsymbol y) = C - \sum_i J(y_i)\). Minimizing the mutual information and
maximizing the negentropy of the components are the same thing.

<div class="pr-demo" data-demo="19_ica/mi"></div>

**Try this:** rotate the uniform sources from \(0^\circ\) to \(45^\circ\): the circles move together (MI grows to about
\(0.31\)) while \(J(y_1)+J(y_2)\) falls by the same amount -- their sum stays at \(C\). With Gaussian sources both curves are
flat.

*Slides: Mutual Information, Mutual Information as Overlap, Mutual Information (cont.)*

## Check your understanding

??? question "What is the latent variable model behind ICA?"
    \(\boldsymbol x = \mathbf A\boldsymbol s\): the observations are linear mixtures of latent, statistically independent,
    non-Gaussian sources \(s_j\) with an unknown constant mixing matrix \(\mathbf A\). Both \(\mathbf A\) and \(\boldsymbol s\)
    are estimated from samples of \(\boldsymbol x\) only.

??? question "Why are the whitened observations not yet the independent components?"
    Whitening only uses the covariance. Any rotation \(\mathbf R\tilde{\boldsymbol x}\) of whitened data is again white, so
    second-order statistics leave one orthogonal matrix (\(n(n-1)/2\) angles) undetermined. Higher-order statistics must find it.

??? question "Why can't ICA separate two Gaussian sources?"
    The whitened Gaussian density depends only on \(\|\tilde{\boldsymbol x}\|\); rotations keep lengths, so every rotated
    version is again a product of independent Gaussians. No statistic can single out the true axes. With at most one
    Gaussian source the problem is identifiable (up to scale, sign and order).

??? question "Why does maximizing non-Gaussianity find a source?"
    \(\boldsymbol w^T\boldsymbol x = \boldsymbol z^T\boldsymbol s\) is a weighted sum of independent sources. By the central
    limit theorem such sums are more Gaussian than the individual sources, so the least Gaussian projection is a single source.

??? question "How can non-Gaussianity be measured, and what are the trade-offs?"
    Kurtosis (simple, but sensitive to outliers), negentropy (theoretically optimal but needs a density; robust
    approximations with \(\log\cosh\)), and mutual information (measures dependence directly; equivalent to negentropy for
    white data).

??? question "What remains ambiguous in the ICA solution?"
    The scale (fixed to unit variance by convention), the sign and the order of the sources.
