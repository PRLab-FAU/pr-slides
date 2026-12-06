# 05 · Naïve Bayes

<div class="slide-links" markdown>
[Slides (PDF)](../slides/05_naive_bayes.pdf){ .btn } [Slides (PowerPoint)](../slides/05_naive_bayes.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Naïve Bayes assumes that the \(d\) features are independent *given the class*: \(p(\boldsymbol x|y)=\prod_{i=1}^d p(x_i|y)\).
    - For Gaussian classes this means a diagonal covariance matrix: \(2d\) instead of \(d+d(d+1)/2\) parameters per class.
    - Gaussian naïve Bayes still has a quadratic boundary, but without mixed terms \(x_ix_j\); with equal variances it is linear.
    - First-order dependency (tridiagonal precision matrix, \(3d-1\) parameters) lies between the two extremes but depends on the feature order.
    - The probabilities of naïve Bayes are over-confident, its decisions often good; zero counts need smoothing.

## The independence assumption {#independence-assumption}

By the chain rule every class-conditional density can be factorized **exactly**:
\(p(\boldsymbol x|y) = p(x_1|y)\prod_{i=2}^d p(x_i|y,x_1,\dots,x_{i-1})\). Nothing is gained yet -- the last factor still
depends on all other components. Dependencies matter: a duplicated feature adds no information, and two weak features can
be strong together.

Naïve Bayes cuts all these dependencies. It assumes that the components of \(\boldsymbol x\) are mutually independent once
the class \(y\) is known:

\[
p(\boldsymbol x|y) = \prod_{i=1}^d p(x_i|y).
\]

This is *conditional* independence given \(y\), not independence of the features overall. For Gaussian classes it is the
same as a **diagonal covariance matrix**. The assumption is rarely true for raw data -- the method is still widely used,
especially for high-dimensional features (text, spam filtering), and that is why it is also called "Idiot's Bayes".

*Slides: Naïve Bayes and Statistical Independency, Naïve Bayes and Statistical Independency (cont.)*

## What naïve Bayes sees {#what-naive-bayes-sees}

Naïve Bayes keeps the marginal density of every feature and multiplies them. The marginals of a correlated Gaussian are
the same as those of the naïve model -- only the tilt of the density, the correlation, is lost.

<div class="pr-demo" data-demo="05_naive_bayes/nb-sees"></div>

**Try this:**

1. With \(\rho=0.8\) compare the points \((1,1)\) and \((1,-1)\): naïve Bayes gives both the same density, the true density
   differs by a factor of about 85, as on the slide.
2. Set \(\rho=0\): now the two models coincide -- for Gaussians, uncorrelated means independent.
3. Change \(\sigma_2\): the naïve model follows the marginal, but stays axis-aligned.

*Slides: What Naïve Bayes Sees*

## The decision rule in log form {#decision-rule}

With Bayes' rule the evidence \(p(\boldsymbol x)\) drops out of the \(\operatorname{argmax}\), and the logarithm (monotonic)
turns the product into a sum:

\[
y^* = \operatorname{argmax}_y \Big( \log p(y) + \sum_{i=1}^d \log p(x_i|y) \Big).
\]

Always implement the log form: a product of a few hundred probabilities below one underflows to zero in floating-point
arithmetic, the sum of the logarithms does not.

*Slides: Naïve Bayes and Statistical Independency (cont.) (decision rule)*

## Counting parameters {#parameter-count}

A full Gaussian class model in \(d=100\) dimensions needs a mean vector (100 numbers) and a symmetric covariance matrix
(\(100\cdot 101/2=5050\) numbers): **5150 parameters per class**. Under the independence assumption only 100 means and 100
variances remain: **200**. The full model grows quadratically with \(d\), naïve Bayes linearly.

Every missing edge in the dependency graph saves parameters. Between the extremes lies the first-order dependency
(\(3d-1\), 299 for \(d=100\)), see below. With typical training sets of 30--100 samples per class, 5150 parameters cannot be
estimated reliably; with \(m\le d\) samples the estimated covariance matrix is even singular and cannot be inverted.

<div class="pr-demo" data-demo="05_naive_bayes/parameters"></div>

**Try this:** set \(d=100\) and read off 5150, 299 and 200. Then switch on the log scale and move \(m\): wherever the gray
line lies below a curve, there are fewer training samples per class than parameters to estimate.

*Slides: Three Dependency Graphs, An Example: Naïve Bayes and Gaussians (three slides), Naïve Bayes (cont.) ("Is there
anything between Bayes and Naïve Bayes?")*

## Full vs. diagonal covariance {#full-vs-diagonal}

With full covariance matrices the Gaussian classifier models correlated classes and gets a general quadratic boundary. With
the naïve assumption both class models become axis-aligned ellipses; the boundary is still quadratic, but it ignores the
correlation and therefore differs from the true one.

<div class="pr-demo" data-demo="05_naive_bayes/full-vs-diagonal"></div>

**Try this:**

1. With \(\rho=0.85\) and \(m=200\): the full model is close to the true boundary (gray), naïve Bayes is clearly worse.
2. Reduce \(m\) to 5--10 and press *New training sample* a few times: now the full model sometimes loses, its 5 parameters
   per class are estimated badly. The effect is much stronger in high dimensions (see [below](#idiots-model)).
3. Set \(\rho=0\): the assumption is true and both models are almost identical.

*Slides: An Example: Naïve Bayes and Gaussians (cont.) (quadratic decision boundary with and without independence)*

## A generalized additive model {#additive-model}

The log-odds of naïve Bayes split into one function per feature:

\[
\log\frac{p(y=0|\boldsymbol x)}{p(y=1|\boldsymbol x)} = \alpha_0 + \sum_{i=1}^d \alpha_{0,i}(x_i), \qquad
\alpha_0 = \log\frac{p(y=0)}{p(y=1)},\quad \alpha_{0,i}(x_i) = \log\frac{p(x_i|y=0)}{p(x_i|y=1)}.
\]

There are no interaction terms between features. For Gaussian naïve Bayes each \(\alpha_{0,i}\) is a quadratic polynomial
\(a_ix_i^2+b_ix_i+c_i\) with \(a_i=\frac{1}{2\sigma_{1,i}^2}-\frac{1}{2\sigma_{0,i}^2}\): the boundary is quadratic without mixed
terms, and **linear** if both classes have the same variance in every feature. Logistic regression on the lifted features
\((x_1^2,\dots,x_d^2,x_1,\dots,x_d,1)\) has the same form -- it is the discriminative counterpart.

<div class="pr-demo" data-demo="05_naive_bayes/gnb-boundary"></div>

**Try this:**

1. The start values are the example of the slide: equal variance in \(x_2\) (\(a_2=0\)), different in \(x_1\) -- a parabola.
2. Make \(\sigma_{0,1}=\sigma_{1,1}\): now \(a_1=0\) as well and the boundary becomes a straight line.
3. Give class 0 the larger variance in both features: the boundary closes around class 1 (an axis-aligned ellipse).

*Slides: Naïve Bayes (logit transform), Naïve Bayes (cont.) (Gaussian naïve Bayes boundary)*

## First-order dependency and the precision matrix {#first-order}

Two ways to beat the curse of dimensionality: reduce the parameter space (independence assumptions, parameter tying) or
reduce the dimension of the features (next chapters). A middle ground between full and no dependency conditions each
feature only on its predecessor:

\[
p(\boldsymbol x|y) = p(x_1|y)\prod_{i=2}^d p(x_i|y,x_{i-1}).
\]

For Gaussians this shows up in the **precision matrix** \(\mathbf\Lambda=\mathbf\Sigma^{-1}\), not in \(\mathbf\Sigma\): it is
tridiagonal, \(\lambda_{i,j}=0\) means "\(x_i\) and \(x_j\) independent given all other components". \(\mathbf\Sigma\) itself is in
general dense, e.g. \(\sigma_{i,j}=\rho^{|i-j|}\) for a stationary chain. Parameters: \(d\) means, \(d\) diagonal and \(d-1\)
off-diagonal entries, \(3d-1\). Tying all diagonal entries to one \(\lambda\) brings it down to \(2d\). Caution: the model
imposes an **order** on the features -- permuting them changes the model.

<div class="pr-demo" data-demo="05_naive_bayes/first-order"></div>

**Try this:**

1. First-order chain: \(\mathbf\Sigma\) has 64 non-zero entries, \(\mathbf\Lambda\) only 22 (tridiagonal).
2. Press *Permute features*: the same model, but in another order the zeros are scattered -- a first-order model fitted in
   this order would be a different model.
3. Switch to *full dependency*: no zeros anywhere; *mutually independent*: both matrices diagonal.

*Slides: Naïve Bayes (cont.) (techniques against the curse of dimensionality, first-order dependency, precision matrix,
tied diagonal elements)*

## Geek Break: copying a feature {#copying-a-feature}

Take one feature with \(p(x|y=0)=\mathcal N(x;1,1)\), \(p(x|y=1)=\mathcal N(x;-1,1)\) and equal priors: the log posterior ratio
is \(2x\). Feed the same feature \(k\) times: naïve Bayes multiplies \(k\) identical factors, the log-ratio becomes \(2kx\) and
the claimed posterior \(1/(1+e^{-2kx})\). The sign of \(2kx\) is the sign of \(x\), so the **decision** does not change -- only
the **confidence** grows. Strongly correlated features act like partial copies.

The *reliability diagram* plots the claimed against the true probability. Under zero-one loss a distorted posterior only
costs a mistake if it crosses \(\frac12\), which can only happen near the decision boundary (Domingos and Pazzani, 1997).

<div class="pr-demo" data-demo="05_naive_bayes/copies"></div>

**Try this:**

1. Reproduce the slide: \(x=0.5\) gives 0.73 (\(k=1\)), 0.88 (\(k=2\)) and 0.98 (\(k=4\)).
2. For \(k=4\) the claim 0.98 means truly 0.73: about 27 % of the samples with this claim belong to class 1.
3. Move \(x\) across 0: both curves cross \(\frac12\) at the same point, the decisions are identical.

*Slides: Copying a feature (1/3)--(3/3), An "idiot's" model? (1/2)*

## Geek Break: why the "idiot's" model works {#idiots-model}

Naïve Bayes has a **bias** (the wrong assumption), but its few parameters are estimated with low **variance**. The full
model is unbiased but needs many more samples. The experiment of the slide: \(d=20\) correlated features
(\(\sigma_{ij}=0.3^{|i-j|}\)), full Gaussian classifier with 230 parameters per class vs. naïve Bayes with 40.

<div class="pr-demo" data-demo="05_naive_bayes/small-sample"></div>

**Try this:**

1. With \(d=20\): naïve Bayes wins for small \(m\); the curves cross near \(m=1000\); for large \(m\)
   the full model approaches the Bayes error and naïve Bayes keeps a gap -- its bias.
2. Set \(d=30\) and press *Run*: at \(m=25\) the full covariance is singular and the full classifier cannot even be evaluated.
3. Set \(d=2\): with only 5 parameters per class the full model is never at a disadvantage.

*Slides: An "idiot's" model? (2/2) Stable estimates*

## Geek Break: zero counts and Laplace smoothing {#zero-counts}

In Bernoulli naïve Bayes \(x_i\in\{0,1\}\) says whether word \(i\) occurs in a mail; the ML estimate is
\(\hat p(x_i=1|y)=n_{i,y}/m_y\). If a word never occurred in the training mails of a class, its estimate is 0 and this single
factor sets the whole class likelihood to 0 -- whatever the other words say. **Laplace (add-one) smoothing** pretends that
each class had two more mails, one with and one without the word:

\[
\hat p(x_i=1|y) = \frac{n_{i,y}+1}{m_y+2}.
\]

For word counts (multinomial model) the rule reads \(\frac{n_{w,y}+1}{N_y+|V|}\) with the vocabulary \(V\).

<div class="pr-demo" data-demo="05_naive_bayes/laplace"></div>

**Try this:**

1. Without smoothing (slide data): spam \(0.8\cdot 0.6\cdot 0 = 0\), ham \(0.01\) -- "meeting" vetoes spam.
2. Tick Laplace smoothing: spam 0.036, ham 0.021, \(p(\text{spam}|\boldsymbol x)=0.64\).
3. Increase \(m_y\) and the counts proportionally: the pull of the smoothing towards \(\frac12\) fades.

*Slides: Zero counts (1/3) A single word vetoes a class, Zero counts (2/3) Laplace smoothing*

## Geek Break: the Bayesian view {#bayesian-view}

Treat \(\theta=p(x_i=1|y)\) as a random variable with a uniform prior \(\mathrm{Beta}(1,1)\). After \(n\) occurrences in \(m\)
mails the posterior is \(\mathrm{Beta}(n+1,m-n+1)\): its **mode** is \(n/m\) (ML), its **mean** \((n+1)/(m+2)\) (Laplace) --
Laplace's rule of succession (1814). A finite sample never justifies a probability of exactly 0.

<div class="pr-demo" data-demo="05_naive_bayes/beta"></div>

**Try this:**

1. \(m=10\), \(n=0\): the posterior \(\mathrm{Beta}(1,11)\) peaks at 0, but its mean is \(1/12\) -- "never seen" becomes "rare".
2. \(n=3\): \(\mathrm{Beta}(4,8)\) with mode 0.3 and mean \(4/12\), as on the slide.
3. Increase the prior \(a\): the estimate is pulled more strongly towards \(\frac12\) (more pretended observations).

*Slides: Zero counts (3/3) The Bayesian view*

## Check your understanding

??? question "What exactly does naïve Bayes assume, and what does it imply for Gaussian classes?"
    The features are mutually independent *given the class*, so \(p(\boldsymbol x|y)=\prod_i p(x_i|y)\). For Gaussian classes
    the covariance matrix of every class is diagonal; only the \(d\) means and \(d\) variances per class remain.

??? question "How many parameters does one Gaussian class need for d = 100 -- full, first order, naïve?"
    Full: \(d+d(d+1)/2=5150\); first-order dependency: \(3d-1=299\) (tridiagonal precision matrix); naïve Bayes: \(2d=200\).

??? question "Is the decision boundary of Gaussian naïve Bayes always linear?"
    No. It is quadratic without mixed terms \(x_ix_j\); the coefficient of \(x_i^2\) vanishes only if both classes have the
    same variance in feature \(i\). With equal variances in all features it is linear.

??? question "Why can naïve Bayes classify well although its probabilities are wrong?"
    Only the \(\operatorname{argmax}\) matters under zero-one loss; a distorted posterior costs a mistake only if it crosses
    \(\frac12\). And its few parameters are estimated reliably from little data (low variance), which often outweighs the bias.

??? question "Where is the first-order dependency visible for Gaussians, and why does the feature order matter?"
    In the precision matrix \(\mathbf\Sigma^{-1}\), which is tridiagonal (\(\mathbf\Sigma\) is dense). Each feature depends only on its
    predecessor, so permuting the features gives a different model -- unlike full or no dependency.

??? question "What does Laplace smoothing fix, and how can it be justified?"
    A zero count gives the estimate 0 and vetoes the class. \((n+1)/(m+2)\) keeps every estimate positive; it is the
    posterior mean of \(\theta\) under a uniform prior, while the ML estimate \(n/m\) is the posterior mode.
