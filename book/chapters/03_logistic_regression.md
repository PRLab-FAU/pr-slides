# 03 · Logistic Regression I

<div class="slide-links" markdown>
[Slides (PDF)](../slides/03_logistic_regression.pdf){ .btn } [Slides (PowerPoint)](../slides/03_logistic_regression.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - For two classes every posterior can be written as a sigmoid: \(p(y=0|\boldsymbol x) = g(F(\boldsymbol x)) = 1/(1+e^{-F(\boldsymbol x)})\), with the log-odds \(F(\boldsymbol x)=\log\frac{p(y=0|\boldsymbol x)}{p(y=1|\boldsymbol x)}\). For \(K\) classes the same trick gives the softmax.
    - The decision boundary is the zero level set \(F(\boldsymbol x)=0\); knowing \(F\) we know the posterior.
    - Gaussian classes give a quadratic \(F(\boldsymbol x)=\boldsymbol x^T\mathbf A\boldsymbol x+\boldsymbol\alpha^T\boldsymbol x+\alpha_0\): the boundary is a conic, and the eigenvalues of \(\mathbf A\) decide which one.
    - With a shared covariance \(\mathbf A=\mathbf 0\) and the boundary is a hyperplane -- more generally for any exponential family with equal dispersion. Priors only add a constant to \(F\).

## A discriminative model {#discriminative}

The Bayes classifier of the last chapter only needs the posterior \(p(y|\boldsymbol x)\). A *generative* approach estimates
the priors \(p(y)\) and class-conditionals \(p(\boldsymbol x|y)\) and combines them with Bayes' rule. Logistic regression is
*discriminative*: it models the posterior \(p(y|\boldsymbol x)\) directly. To see which form that posterior must have, we
nevertheless start from Bayes' rule.

*Slides: Logistic Regression*

## Posteriors and the logistic function {#logistic-function}

For two classes \(y\in\{0,1\}\) Bayes' rule and the marginalization \(p(\boldsymbol x)=\sum_y p(y)p(\boldsymbol x|y)\) give

\[
p(y=0|\boldsymbol x) = \frac{1}{1+\frac{p(y=1)p(\boldsymbol x|y=1)}{p(y=0)p(\boldsymbol x|y=0)}}
= \frac{1}{1+e^{-F(\boldsymbol x)}},\qquad
F(\boldsymbol x)=\log\frac{p(y=0|\boldsymbol x)}{p(y=1|\boldsymbol x)} .
\]

The trick is only "a ratio is \(e\) to the log of the ratio". Nothing is assumed yet -- this holds for *any* densities.
The other posterior is \(p(y=1|\boldsymbol x) = 1/(1+e^{F(\boldsymbol x)})\): swapping the classes flips the sign of \(F\).
The function \(g(x)=1/(1+e^{-x})\) is the **logistic** or **sigmoid** function. Its key properties:

- it maps \(\mathbb R\) onto \((0,1)\), so any \(F(\boldsymbol x)\) becomes a probability;
- point symmetry \(g(-x)=1-g(x)\);
- derivative \(g'(x)=g(x)\,(1-g(x))\), largest at \(x=0\) with \(g'(0)=\frac14\) -- we need this for the gradient in chapter 04;
- \(g(ax)\) approaches the step function for \(a\to\infty\): a smooth, differentiable version of a hard decision.

<div class="pr-demo" data-demo="03_logistic_regression/sigmoid"></div>

**Try this:**

1. Drag the point to \(x=0\): \(g=\frac12\) and the slope is \(\frac14\) (for \(a=1\)). Check \(g(-x)=1-g(x)\) with the gray dot.
2. Increase \(a\) from 1 to 4 as on the slide, then to 10. The curve approaches the dashed step -- a very confident posterior.
3. Compare the orange curve with the bars on the right: the slope \(a\,g(1-g)\) follows from the bar \(g(ax)\) alone -- the derivative needs no new function evaluations.

*Slides: Posteriors and the Logistic Function, The Sigmoid Function at a Glance, Posteriors and the Logistic Function (cont.) with \(g(ax)\)*

## Why "regression"? Odds and log-odds {#log-odds}

The **odds** of an event with probability \(p\) are \(p/(1-p)\) ("4 to 1" for \(p=0.8\)); the **log-odds** or **logit**
\(\log\frac{p}{1-p}\) can take every real value (\(p=0.8\mapsto 1.39\), \(p=0.2\mapsto -1.39\)). It is the inverse of the
sigmoid, and \(F(\boldsymbol x)\) *is* the log-odds of class 0. A real-valued function can be fitted by regression -- that is
the "regression" in logistic regression. The classification only happens afterwards, by thresholding
\(g(F(\boldsymbol x))\) at \(\frac12\), i.e. \(F(\boldsymbol x)=0\).

<div class="pr-demo" data-demo="03_logistic_regression/log-odds"></div>

**Try this:**

1. With the slide example \(F(x)=1.5-x\), drag the point to \(x=1.5\): \(F=0\), odds 1:1, \(p=\frac12\).
2. Drag to where \(p(y=0|x)=0.8\): the log-odds there are 1.39 and the odds 4:1.
3. Make the slope steeper: the threshold stays at \(-w_0/w_1\), only the confidence around it changes.

*Slides: Geek Break "Why regression? (1/2) Odds and log-odds", "(2/2) Regress first, threshold later"*

## More than two classes: the softmax {#softmax}

Every term of Bayes' rule is positive, so for \(K\) classes write \(p(y=k)p(\boldsymbol x|y=k)=e^{F_k(\boldsymbol x)}\) with the
score \(F_k\). Then

\[
p(y=k|\boldsymbol x) = \frac{e^{F_k(\boldsymbol x)}}{\sum_{j=1}^K e^{F_j(\boldsymbol x)}} ,
\]

the **softmax**. Adding the same constant to all scores changes nothing; for two classes it is exactly the sigmoid with
\(F=F_0-F_1\); scaling all scores by \(a\to\infty\) gives the one-hot \(\operatorname{argmax}\) ("soft argmax"). The output
layer of a classification network is this posterior -- the network only learns the scores.

<div class="pr-demo" data-demo="03_logistic_regression/softmax"></div>

**Try this:**

1. With scores \((2,1,0)\) check the slide numbers \((0.67, 0.24, 0.09)\).
2. Press *add +1 to all scores*: the probabilities do not change -- only differences of scores matter.
3. Move \(a\) to 0 (all \(\frac13\)) and to 5 (almost one-hot).

*Slides: Geek Break "Softmax (1/2) Bayes' rule for K classes", "Softmax (2/2) Two classes and the sharp limit"*

## The decision boundary \(F(\boldsymbol x)=0\) {#decision-boundary}

On the decision boundary both posteriors are equal, so \(\log 1=0\): the boundary is the zero level set \(F(\boldsymbol x)=0\),
a point in 1-D, a curve in 2-D, a \((d-1)\)-dimensional surface in \(\mathbb R^d\). Conversely, given \(F\) we immediately
have the posterior \(g(F(\boldsymbol x))\). For two 1-D Gaussians \(\mathcal N(x;\mu_y,\sigma_y^2)\) the function \(F\) is a
quadratic in \(x\). If \(\sigma_0\ne\sigma_1\) it can have **two** zeros: the wider class wins on both tails, and its decision
region is not connected.

<div class="pr-demo" data-demo="03_logistic_regression/posterior1d"></div>

**Try this:**

1. The default is the slide example \(\mu_0=0,\sigma_0=0.6,\mu_1=1,\sigma_1=1.6\): the thresholds are at \(-1.17\) and \(0.84\).
2. Choose *σ₀ = σ₁ = 0.25*: the posterior is almost a step at the midpoint \(-0.5\). Far away from both Gaussians it is still
   0 or 1 -- the posterior says which class is *more* likely, not how typical the point is.
3. Make \(\sigma_0=\sigma_1\): one threshold remains and \(F\) becomes linear.

*Slides: Decision Boundary, Decision Boundary (cont.) (lemma, proof, two Gaussians and their posteriors, 1-D example with unequal variances)*

## Gaussian classes: quadratic boundaries and conics {#gaussian-boundary}

Inserting \(p(\boldsymbol x|y)=\mathcal N(\boldsymbol x;\boldsymbol\mu_y,\boldsymbol\Sigma_y)\) into \(F\) and expanding the two
Mahalanobis distances gives \(F(\boldsymbol x)=\boldsymbol x^T\mathbf A\boldsymbol x+\boldsymbol\alpha^T\boldsymbol x+\alpha_0\) with

\[
\mathbf A=\tfrac12(\boldsymbol\Sigma_1^{-1}-\boldsymbol\Sigma_0^{-1}),\quad
\boldsymbol\alpha^T=\boldsymbol\mu_0^T\boldsymbol\Sigma_0^{-1}-\boldsymbol\mu_1^T\boldsymbol\Sigma_1^{-1},\quad
\alpha_0=\log\frac{p(y=0)}{p(y=1)}+\tfrac12\Big(\log\frac{\det(2\pi\boldsymbol\Sigma_1)}{\det(2\pi\boldsymbol\Sigma_0)}
+\boldsymbol\mu_1^T\boldsymbol\Sigma_1^{-1}\boldsymbol\mu_1-\boldsymbol\mu_0^T\boldsymbol\Sigma_0^{-1}\boldsymbol\mu_0\Big).
\]

In 2-D, \(F=ax_1^2+bx_1x_2+cx_2^2+dx_1+ex_2+f=0\) is a **conic section**. The signs of the eigenvalues of \(\mathbf A\)
decide its type: \(\mathbf A=\mathbf 0\) a line, \(\mathbf A\) definite an ellipse (circle), singular a parabola, indefinite a
hyperbola. Means and priors only move and scale the curve.

If both classes share one covariance \(\boldsymbol\Sigma\), the quadratic term cancels: \(\mathbf A=\mathbf 0\),
\(\boldsymbol\alpha=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_0-\boldsymbol\mu_1)\) and the boundary is a hyperplane. It is in general
**not** the perpendicular bisector of the means: \(\boldsymbol\mu_0-\boldsymbol\mu_1\) is "seen through" \(\boldsymbol\Sigma^{-1}\),
so the line follows the elongation of the clouds. Only for \(\boldsymbol\Sigma=\sigma^2\mathbf I\) (or after whitening, chapter
06) is it the bisector.

<div class="pr-demo" data-demo="03_logistic_regression/gauss2d"></div>

**Try this:**

1. Step through the examples *line*, *circle*, *parabola*, *hyperbola* and compare the eigenvalues with the slide
   "Which Conic? Read It off A" (\(0,0\); \(-1.19,-1.19\); \(-0.375,0\); \(\pm1.875\)). In the hyperbola case the orange region
   has two parts.
2. Choose *shared Σ, ρ = 0.8*: \(\boldsymbol\alpha=(-5.56, 4.44)\) and the boundary is the line \(x_2=1.25x_1\), not \(x_1=0\).
   Set \(\rho=0\): now it is the bisector.
3. In the general example drag a mean far away: the conic is moved and scaled, its type does not change. Tick *shared Σ* to
   see the curve straighten.

*Slides: Decision Boundary (cont.) (Gaussian example, A, α, α₀, 2-D sample sets, quadratic polynomials, posterior surface), Which Conic? Read It off A, Decision Boundary in Distributions with Equal Dispersion, Shared Covariance, Tilted Boundary*

## How priors move the boundary {#priors}

The priors appear only in the constant: \(F(\boldsymbol x)=F_{=}(\boldsymbol x)+\log\frac{p(y=0)}{p(y=1)}\), where \(F_=\) is
\(F\) for equal priors. The boundary is therefore the level set \(F_=(\boldsymbol x)=-\log\frac{p(y=0)}{p(y=1)}\) of one fixed
function. For a linear \(F\) the line moves in parallel, away from the more probable class; for a quadratic \(F\) a different
contour is selected, which can grow, shrink or bend. The class-conditionals themselves never change.

<div class="pr-demo" data-demo="03_logistic_regression/priors"></div>

**Try this:**

1. Shared \(\boldsymbol\Sigma\): set \(p(y=0)=0.8\). The line moves to \(x_1=0.69\), towards the orange class.
2. Concentric classes: the boundary circle has radius 0.52, 1.22 and 1.65 for \(p(y=0)=0.2, 0.5, 0.8\) -- it changes size, not position.
3. Push \(p(y=0)\) to 0.02: in the concentric case the blue region shrinks to a tiny disc.

*Slides: Decision Boundary (cont.) "How priors move the boundary"*

## The exponential family {#exponential-family}

Linearity of \(F\) is not special to Gaussians. A density belongs to the **exponential family** if it can be written as

\[
p(\boldsymbol x;\boldsymbol\theta,\phi)=\exp\Big(\frac{\boldsymbol\theta^T\boldsymbol x-b(\boldsymbol\theta)}{a(\phi)}+c(\boldsymbol x,\phi)\Big)
\]

with the natural (location) parameter \(\boldsymbol\theta\) and the dispersion \(\phi\). Only \(\boldsymbol\theta^T\boldsymbol x\)
couples parameter and data, and it is linear in \(\boldsymbol x\). Gaussian (fixed \(\sigma\)), Bernoulli, binomial (fixed
\(n\)), Poisson and exponential distributions are members; for the Bernoulli, \(\theta=\log\frac{p}{1-p}\) is the logit and
\(p=g(\theta)\) -- the sigmoid again. The hypergeometric distribution is *not* a member: its support depends on the parameter
\(M\), but \(e^{(\cdot)}\) is never zero.

The **log-partition function** \(b(\theta)\) is what makes the probabilities sum to one. Its derivatives give the moments,
\(E[x]=b'(\theta)\) and \(\operatorname{Var}[x]=a(\phi)\,b''(\theta)\). Since a variance is never negative, \(b\) is convex -- the
reason why the logistic regression log-likelihood is concave (chapter 04). For the Bernoulli, \(b''=g(1-g)\): the sigmoid
derivative is the Bernoulli variance.

<div class="pr-demo" data-demo="03_logistic_regression/expfamily"></div>

**Try this:**

1. Bernoulli with \(p=0.73\) (\(\theta\approx1\)): \(b(1)=\log 3.72=1.31\), and the tangent slope is \(p\) itself.
2. Poisson: move \(\lambda\) and compare \(b'(\theta)\) and \(b''(\theta)\) with the numerical mean and variance -- both equal \(\lambda\).
3. Hypergeometric: move \(M\) and watch the support (the bars that can be non-zero) change with the parameter.

*Slides: Decision Boundary in Distributions with Equal Dispersion (cont.) (note, definition), Exponential Family (Gaussian, exponential, binomial, Poisson, hypergeometric, canonical-form table), Geek Break "What does b(θ) do? (1/3)--(3/3)"*

## Equal dispersion gives a linear boundary {#equal-dispersion}

**Lemma:** if all class-conditionals belong to the same exponential family with the same dispersion \(\phi\), the boundary is
linear. Inserting the canonical form into \(F\), the only nonlinear term \(c(\boldsymbol x,\phi)\) appears in both classes and
cancels:

\[
F(\boldsymbol x)=\underbrace{\frac{(\boldsymbol\theta_0-\boldsymbol\theta_1)^T}{a(\phi)}}_{\boldsymbol\alpha^T}\boldsymbol x
+\underbrace{\log\frac{p(y=0)}{p(y=1)}-\frac{b(\boldsymbol\theta_0)-b(\boldsymbol\theta_1)}{a(\phi)}}_{\alpha_0}.
\]

Example: word counts \(k\) in ham (\(\lambda_0=3\)) and spam (\(\lambda_1=8\)) e-mails, Poisson, equal priors:
\(F(k)=(\log 3-\log 8)k-(3-8)=5-0.981k\), zero at \(k=5.1\). Read backwards, **choosing the shape of \(F\) is an assumption
about the densities**: a linear \(F\) can only cut once, a class that surrounds the other needs a quadratic \(F\). The converse
does not hold -- skewed exponential densities also give a single linear cut.

<div class="pr-demo" data-demo="03_logistic_regression/equal-dispersion"></div>

**Try this:**

1. Poisson ham/spam: check \(F(k)=5-0.981k\) and the decision "\(k\le5\) ham, \(k\ge6\) spam".
2. *Exponential* with \(\lambda_0=1,\lambda_1=3\): \(F(x)=\log\frac13+2x\), one cut at \(x=0.55\), although the densities are not Gaussian at all.
3. *Gaussian, different σ*: \(F=\log2-\frac38x^2\) has two zeros at \(\pm1.36\). Set \(\sigma_0=\sigma_1\): both classes are now identical and \(F\) is constant -- only the priors decide.

*Slides: Decision Boundary (cont.) (lemma and proof), Equal Dispersion: Two Poisson Classes, Geek Break "Choosing F(x) (1/2) One cut or two?", "(2/2) What your choice assumes", Lessons Learned*

## Check your understanding

??? question "Is writing the posterior as \(g(F(\boldsymbol x))\) an assumption?"
    No. With \(F(\boldsymbol x)=\log\frac{p(y=0|\boldsymbol x)}{p(y=1|\boldsymbol x)}\) it is an exact rewriting of Bayes' rule for
    any densities. The modeling assumption only enters when we choose the form of \(F\) (linear, quadratic, a network).

??? question "What is the criterion for the decision boundary?"
    Equal posteriors, \(p(y=0|\boldsymbol x)=p(y=1|\boldsymbol x)\), i.e. \(F(\boldsymbol x)=0\). Given \(F\), the posterior is
    \(p(y=0|\boldsymbol x)=1/(1+e^{-F(\boldsymbol x)})\).

??? question "Which shape has the boundary between two Gaussian classes?"
    In general a quadratic \(F\) with \(\mathbf A=\frac12(\boldsymbol\Sigma_1^{-1}-\boldsymbol\Sigma_0^{-1})\): in 2-D a conic, whose
    type follows from the signs of the eigenvalues of \(\mathbf A\). With a shared covariance \(\mathbf A=\mathbf 0\) and the
    boundary is a hyperplane with normal \(\boldsymbol\Sigma^{-1}(\boldsymbol\mu_0-\boldsymbol\mu_1)\).

??? question "What does a change of the priors do to the boundary?"
    It adds the constant \(\log\frac{p(y=0)}{p(y=1)}\) to \(F\). The boundary becomes another level set of the same function: a
    linear boundary shifts in parallel away from the more probable class, a quadratic one can change its size and shape.

??? question "Why is the hypergeometric distribution not in the exponential family?"
    Its support \(\max(0,n+M-N)\le k\le\min(n,M)\) depends on the parameter \(M\). In the canonical form the exponential is never
    zero, so the support cannot depend on \(\boldsymbol\theta\).
