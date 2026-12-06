# 04 · Logistic Regression II

<div class="slide-links" markdown>
[Slides (PDF)](../slides/04_logistic_regression_2.pdf){ .btn } [Slides (PowerPoint)](../slides/04_logistic_regression_2.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Lifting \(\boldsymbol x\mapsto\boldsymbol x'\) (monomials) writes any polynomial \(F\) as a scalar product \(\boldsymbol\theta^T\boldsymbol x'\): nonlinear in the data, linear in the parameters.
    - With \(p(y=1|\boldsymbol x)=g(\boldsymbol\theta^T\boldsymbol x)\) the log-likelihood is \(\mathcal L(\boldsymbol\theta)=\sum_i\big(y_i\log g(\boldsymbol\theta^T\boldsymbol x_i)+(1-y_i)\log(1-g(\boldsymbol\theta^T\boldsymbol x_i))\big)\); its negative is the cross-entropy (log loss).
    - Gradient \(\sum_i(y_i-g(\boldsymbol\theta^T\boldsymbol x_i))\boldsymbol x_i\), Hessian \(-\sum_i g_i(1-g_i)\boldsymbol x_i\boldsymbol x_i^T\): \(\mathcal L\) is concave.
    - Newton-Raphson adapts the step to the curvature; in matrix form it is iteratively reweighted least squares (IRLS).
    - For linearly separable data there is no finite maximizer -- the weights grow without bound unless we regularize.

## Parameterization: lifting the features {#lifting}

So far \(F(\boldsymbol x)\) was any function, e.g. the quadratic \(\boldsymbol x^T\mathbf A\boldsymbol x+\boldsymbol\alpha^T\boldsymbol x+\alpha_0\)
from Gaussian classes. Written out in 2-D it is \(a_{11}x_1^2+(a_{12}+a_{21})x_1x_2+a_{22}x_2^2+\alpha_1x_1+\alpha_2x_2+\alpha_0\),
i.e. the scalar product \(F(\boldsymbol x)=\boldsymbol\theta^T\boldsymbol x'\) of

\[
\boldsymbol\theta=(a_{11},\,a_{12}+a_{21},\,a_{22},\,\alpha_1,\,\alpha_2,\,\alpha_0)^T,\qquad
\boldsymbol x'=(x_1^2,\,x_1x_2,\,x_2^2,\,x_1,\,x_2,\,1)^T .
\]

The unknowns \(\boldsymbol\theta\) enter **linearly**; the nonlinear monomials contain only measured data and are computed
once. The quadratic boundary in \(\mathbb R^2\) becomes a hyperplane in \(\mathbb R^6\); the constant 1 absorbs the offset.
The price is the dimension, \((d+1)(d+2)/2\) components for a quadratic in \(\mathbb R^d\); kernel methods push this idea to the
extreme. From now on \(\boldsymbol x\) denotes the (lifted) feature vector and the model is \(g(\boldsymbol\theta^T\boldsymbol x)\).

<div class="pr-demo" data-demo="04_logistic_regression_2/lifting"></div>

**Try this:**

1. *linear*: no line separates the ring from the inner class. Switch to *squares*: on the right the circle has become a
   straight line in the \((x_1^2,x_2^2)\)-plane.
2. Press *Move inner class off-centre*: the squares map fails (it only measures the distance to the origin). The *full
   quadratic* lifting handles circles and ellipses anywhere.
3. Add a few blue dots outside the ring: no lifting can separate them any more, the fit compromises.

*Slides: Parameterization, Parameterization (cont.) (linear in the parameters, lifting in action, parameterized logistic function)*

## The log-likelihood function {#log-likelihood}

The model is \(p(y=1|\boldsymbol x)=g(\boldsymbol\theta^T\boldsymbol x)\), \(p(y=0|\boldsymbol x)=1-g(\boldsymbol\theta^T\boldsymbol x)\).
(Chapter 03 attached the sigmoid to class 0: \(\boldsymbol\theta^T\boldsymbol x\) plays the role of \(-F(\boldsymbol x)\) -- only a
convention.) With labels 0 and 1 both cases fit into one Bernoulli formula,
\(p(y|\boldsymbol x)=g(\boldsymbol\theta^T\boldsymbol x)^{y}(1-g(\boldsymbol\theta^T\boldsymbol x))^{1-y}\): the label works as a switch.
For \(m\) independent training samples the maximum likelihood estimate maximizes

\[
\mathcal L(\boldsymbol\theta)=\sum_{i=1}^m\Big(y_i\log g(\boldsymbol\theta^T\boldsymbol x_i)+(1-y_i)\log\big(1-g(\boldsymbol\theta^T\boldsymbol x_i)\big)\Big)
=\sum_{i=1}^m\Big(y_i\boldsymbol\theta^T\boldsymbol x_i+\log\big(1-g(\boldsymbol\theta^T\boldsymbol x_i)\big)\Big).
\]

\(-\mathcal L\) is convex, so every local optimum is global. **Caveat:** if the data are linearly separable, \(\mathcal L\) keeps
increasing towards 0 as \(\|\boldsymbol\theta\|\to\infty\) -- the sigmoid becomes a step and no finite maximizer exists. Remedy:
regularize, \(\mathcal L(\boldsymbol\theta)-\lambda\|\boldsymbol\theta\|^2\), or stop early.

<div class="pr-demo" data-demo="04_logistic_regression_2/likelihood1d"></div>

**Try this:**

1. The four samples of the slide are separable: move \(\theta\) to 6 -- \(\mathcal L\) is still increasing, the maximizer is at infinity.
2. Tick the overlapping sample \(x=1.5,y=0\): now there is a finite maximum at \(\theta^*=0.87\).
3. Remove it again and raise \(\lambda\): the penalty creates a finite maximum even for separable data.

*Slides: Log-Likelihood Function, Log-Likelihood Function (cont.) (Bernoulli form, sum of logs, simplification, notes for the expert)*

## Entropy, cross-entropy and Kullback--Leibler {#cross-entropy}

An outcome with probability \(p(y)\) has the **surprise** \(-\log_2 p(y)\) bits (a coin side 1 bit, a die face 2.58 bits).
The **entropy** \(H(p)=-\sum_y p(y)\log p(y)\) is the average surprise. Measuring the surprise with a model \(q\) but averaging
over the truth \(p\) gives the **cross-entropy** \(H(p,q)=-\sum_y p(y)\log q(y)\ge H(p)\). The gap is the
**Kullback--Leibler divergence** \(\mathrm{KL}(p\|q)=\sum_y p(y)\log\frac{p(y)}{q(y)}\ge 0\) -- zero only for \(q=p\), and not
symmetric. For one training sample the "truth" is the one-hot label \(p=(1-y_i,y_i)\) and the model is
\(q=(1-g,g)\): the cross-entropy is exactly the negative log-likelihood of that sample. Maximizing \(\mathcal L\) = minimizing
cross-entropy = minimizing KL.

<div class="pr-demo" data-demo="04_logistic_regression_2/entropy"></div>

**Try this:**

1. Truth \(p=(0.9,0.1)\), model \(q=(0.5,0.5)\): \(H(p)=0.47\), \(H(p,q)=1\), \(\mathrm{KL}(p\|q)=0.53\) but \(\mathrm{KL}(q\|p)=0.74\) bit.
2. Move \(q\) to \(p\): the orange KL bar vanishes, the cross-entropy reaches its minimum \(H(p)\).
3. Set \(p(y=1)=1\) (a training sample with label 1) and \(q(y=1)=0.8\): \(H(p,q)=-\log 0.8=0.22\) nats, the log loss of that sample.

*Slides: Geek Break "Entropy (1/2), (2/2)", "Cross-entropy (1/2), (2/2)", "Kullback--Leibler (1/2), (2/2)"*

## Likelihood vs. loss {#log-loss}

Statistics maximizes the likelihood \(\prod_i p_i\); deep-learning code minimizes the **average loss**
\(\frac1m\sum_i\ell_i\), \(\ell_i=-\log p_i\). The log is increasing, so the optimum is the same -- but the product underflows
(\(0.9^{1000}\approx2\cdot10^{-46}\)), the mean does not. For logistic regression \(\ell_i\) is the **binary cross-entropy** or
**log loss** of \(z=\boldsymbol\theta^T\boldsymbol x_i\). It is \(\log 2\) at \(z=0\), tends to 0 for confident correct predictions
(never reaching it) and grows like \(|z|\) for confident mistakes. Compared with the perceptron loss \(\max(0,-z)\) of chapter 09
it is smooth and still pushes correctly classified samples away from the boundary.

<div class="pr-demo" data-demo="04_logistic_regression_2/logloss"></div>

**Try this:**

1. Drag \(z\) far to the left with \(y=1\): the loss approaches the dashed line \(|z|\) -- it grows linearly, not exponentially.
2. Compare with the gray perceptron loss: for \(z>0\) it is exactly 0, the log loss is small but positive.
3. On the right: the naive single-precision loss shows rounding steps from \(z\approx14\) and becomes \(\infty\) at \(z\approx16.6\),
   although the exact loss is just \(\approx z\).

*Slides: Geek Break "Likelihood vs. loss (1/2) From product to mean", "(2/2) The log loss of one sample"*

## Newton-Raphson iteration {#newton-raphson}

Gradient ascent needs a step size: too large overshoots, too small crawls. Newton-Raphson takes the second-order Taylor
polynomial \(f(x_0+h)\approx f(x_0)+f'(x_0)h+\frac12f''(x_0)h^2\) and jumps to the extremum of this parabola:

\[
x_1=x_0-\frac{f'(x_0)}{f''(x_0)},\qquad
\boldsymbol\theta^{(k+1)}=\boldsymbol\theta^{(k)}-\Big(\frac{\partial^2\mathcal L}{\partial\boldsymbol\theta\,\partial\boldsymbol\theta^T}\Big)^{-1}\frac{\partial\mathcal L}{\partial\boldsymbol\theta}.
\]

The step is slope divided by curvature -- an **automatic step size**. For \(f(x)=0.001x^4\) every Newton step is
\(x_{k+1}=\frac23x_k\). Near an optimum with positive curvature Newton roughly squares the error in every step.

<div class="pr-demo" data-demo="04_logistic_regression_2/newton1d"></div>

**Try this:**

1. \(f=0.001x^4\) from \(x_0=-10\): Newton shrinks \(|x|\) by \(\frac23\) per step (only linear convergence, because \(f''(0)=0\)).
   Set \(\eta=5\): gradient descent jumps between \(\pm10\) forever; \(\eta=1\) crawls.
2. Switch to \(-\mathcal L(\theta)\) of the 1-D data: Newton reaches an error of \(10^{-9}\) in 4 steps, gradient descent with
   \(\eta=0.3\) is still at \(10^{-3}\) after 8 -- the numbers of the Geek Break.
3. Drag the start point and watch the orange Taylor parabola: Newton always jumps to its vertex.

*Slides: Maximization of the log-likelihood function, Newton-Raphson Iteration, Newton-Raphson Iteration (cont.), Geek Break "No Newton for deep nets? (2/2) Use it where it fits"*

## Why not Newton for deep networks? {#newton-deep-nets}

With \(d\) parameters the gradient has \(d\) entries, the Hessian \(d^2\), and solving the Newton system costs about \(d^3\)
operations. At 4 bytes per number the 6 parameters of the quadratic lifting need 144 bytes; \(d=10^6\) already needs 4 terabytes,
and an 80 GB GPU holds a Hessian only up to \(d\approx1.4\cdot10^5\). Large networks therefore use first-order methods
(momentum, Adam), medium problems quasi-Newton methods such as L-BFGS, and small models like logistic regression plain Newton.

*Slides: Geek Break "No Newton for deep nets? (1/2) The memory bill", "(2/2) Use it where it fits"*

## The gradient: every sample pulls {#gradient}

Using \(g'=g(1-g)\) the gradient collapses to

\[
\frac{\partial\mathcal L}{\partial\boldsymbol\theta}=\sum_{i=1}^m\big(y_i-g(\boldsymbol\theta^T\boldsymbol x_i)\big)\,\boldsymbol x_i .
\]

Each sample pulls \(\boldsymbol\theta\) along \(\boldsymbol x_i\), weighted by its prediction error. Confidently correct samples
contribute almost nothing; a misclassified \(y_i=1\) pulls along \(+\boldsymbol x_i\), a misclassified \(y_i=0\) along
\(-\boldsymbol x_i\). It is the perceptron update made soft. Setting the gradient to zero has no closed-form solution because
\(g\) is nonlinear -- hence the iteration. Deriving it by hand also pays off numerically: automatic differentiation would compute
\(\frac{\partial\ell}{\partial s}\cdot\frac{\partial s}{\partial z}\) with a log and a division, while the cancelled form is just
\(g(z)-y\) (compare the chain-rule readout with the slope of the tangent in the log-loss demo above).

<div class="pr-demo" data-demo="04_logistic_regression_2/gradient"></div>

**Try this:**

1. Slide example \(\boldsymbol\theta=(1,0)\): the gradient is \((-0.438, 2.792)\); after one step with \(\eta=0.25\),
   \(\boldsymbol\theta\approx(0.89,0.70)\) and all six samples are correct.
2. Drag a blue sample deep into the orange region: its arrow becomes long and dominates the sum.
3. Take several steps with \(\eta=1\): \(\|\boldsymbol\theta\|\) keeps growing -- these six samples are separable.

*Slides: Gradient of the Log-Likelihood Function, Gradient of the Log-Likelihood Function (cont.), Geek Break "Gradients by hand? (1/2) What autograd computes", "(2/2) Never take log 0"*

## Hessian and IRLS: Newton in matrix form {#training}

Differentiating once more gives the Hessian \(\frac{\partial^2\mathcal L}{\partial\boldsymbol\theta\,\partial\boldsymbol\theta^T}=-\sum_i w_i\boldsymbol x_i\boldsymbol x_i^T\)
with \(w_i=g(\boldsymbol\theta^T\boldsymbol x_i)(1-g(\boldsymbol\theta^T\boldsymbol x_i))\in(0,\frac14]\). For any \(\boldsymbol v\),
\(\boldsymbol v^T\mathbf H\boldsymbol v=-\sum_iw_i(\boldsymbol v^T\boldsymbol x_i)^2\le0\): \(\mathcal L\) is concave. With
\(\mathbf X=(\boldsymbol x_1,\dots,\boldsymbol x_m)^T\), \(\mathbf W=\operatorname{diag}(w_i)\) the Newton update reads

\[
\boldsymbol\theta^{(k+1)}=\boldsymbol\theta^{(k)}+(\mathbf X^T\mathbf W\mathbf X)^{-1}\mathbf X^T(\boldsymbol y-\boldsymbol g)
=(\mathbf X^T\mathbf W\mathbf X)^{-1}\mathbf X^T\mathbf W\boldsymbol z,\qquad
\boldsymbol z=\mathbf X\boldsymbol\theta^{(k)}+\mathbf W^{-1}(\boldsymbol y-\boldsymbol g),
\]

a weighted least-squares problem whose weights and targets change in every iteration: **iteratively reweighted least
squares**. Start with \(\boldsymbol\theta^{(0)}=\boldsymbol 0\); a handful of iterations suffice. The demo uses a boundary
through the origin (\(\boldsymbol\theta\in\mathbb R^2\)) so that the whole cross-entropy surface fits into one picture.

<div class="pr-demo" data-demo="04_logistic_regression_2/training"></div>

**Try this:**

1. Overlapping classes, Newton: *Step* a few times -- the path lands in the minimum of the surface after about five steps.
   Switch to gradient ascent: many small steps along the valley.
2. Watch the red rings: the weights \(w_i\) are large only near the boundary. Samples far away hardly influence the Newton step.
3. Choose *linearly separable*: both methods walk off to infinity, \(\|\boldsymbol\theta\|\) grows and \(-\mathcal L\to0\) -- the valley
   on the right never closes. Raise \(\lambda\): now there is a finite minimum.
4. Click far away on the right (e.g. \(\boldsymbol\theta=(-4,3)\)) and run Newton: without a line search the pure Newton step can
   overshoot badly. Convexity guarantees a unique optimum, not that every method reaches it from everywhere.

*Slides: Hessian of the Log-Likelihood Function, Newton-Raphson in Matrix Form*

## Perceptron and logistic regression {#perceptron}

A single neuron with inputs \(x_1,\dots,x_d\), a bias input \(x_0=1\), weights \(\boldsymbol\alpha\) and a sigmoid activation
computes \(g(\boldsymbol\alpha^T\boldsymbol x)\) -- it **is** logistic regression. Its decision boundary is a hyperplane in its
input space; with lifted inputs \(\boldsymbol x'\) it draws curved boundaries (lifting demo above), and stacking neurons gives
the multi-layer perceptron (chapter 10). The difference to Rosenblatt's perceptron (chapter 09) is the loss: the perceptron only
reacts to mistakes, logistic regression weights every sample by its error \(y_i-g_i\).

*Slides: Perceptron and Logistic Regression, Lessons Learned*

## Check your understanding

??? question "How can a nonlinear function be written as a scalar product?"
    Lift the features to all monomials, e.g. \(\boldsymbol x'=(x_1^2,x_1x_2,x_2^2,x_1,x_2,1)^T\), and collect the coefficients in
    \(\boldsymbol\theta\). Then \(F(\boldsymbol x)=\boldsymbol\theta^T\boldsymbol x'\): nonlinear in \(\boldsymbol x\), linear in \(\boldsymbol\theta\).

??? question "What is the objective function of the ML estimation?"
    The log-likelihood \(\mathcal L(\boldsymbol\theta)=\sum_i\big(y_i\log g(\boldsymbol\theta^T\boldsymbol x_i)+(1-y_i)\log(1-g(\boldsymbol\theta^T\boldsymbol x_i))\big)\),
    to be maximized; equivalently, the cross-entropy \(-\mathcal L\) is minimized.

??? question "What is the difference between gradient descent and Newton-Raphson?"
    Gradient descent uses only the gradient and a step size that must be tuned. Newton-Raphson also uses the Hessian: it jumps to
    the extremum of the local quadratic approximation, so the step size follows from the curvature -- at the cost of \(d^2\)
    memory and \(d^3\) operations per step.

??? question "What is the Newton-Raphson update for logistic regression?"
    \(\boldsymbol\theta^{(k+1)}=\boldsymbol\theta^{(k)}+(\mathbf X^T\mathbf W\mathbf X)^{-1}\mathbf X^T(\boldsymbol y-\boldsymbol g)\) with
    \(\mathbf W=\operatorname{diag}(g_i(1-g_i))\) -- iteratively reweighted least squares.

??? question "What happens on linearly separable training data?"
    \(\mathcal L\) increases towards 0 as \(\|\boldsymbol\theta\|\to\infty\): there is no finite maximizer and the weights grow without
    bound. The classification is fine, but the confidences become 0/1. Regularize with \(-\lambda\|\boldsymbol\theta\|^2\) or stop early.
