# 08 · Norms and Norm Dependent Linear Regression

<div class="slide-links" markdown>
[Slides (PDF)](../slides/08_norms.pdf){ .btn } [Slides (PowerPoint)](../slides/08_norms.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - A norm decides which vectors count as "short"; its **unit ball** shows everything about it. \(L_p\) is a norm only for
      \(p\ge1\) -- exactly when the ball is convex.
    - Least squares (\(L_2\)) is an orthogonal projection with a closed form; \(L_1\) and \(L_\infty\) regression are
      **linear programs** and give the median-like (robust) and the minimax fit.
    - As regularizers, \(L_2\) (ridge) shrinks all coefficients, \(L_1\) (lasso) **soft-thresholds** them and produces exact
      zeros; with too few equations, \(L_1\) minimization recovers sparse vectors (**compressed sensing**).
    - Every penalty is a noise model: \(\phi(r)=-\log p(r)\), Gaussian \(\leftrightarrow r^2\), Laplace \(\leftrightarrow|r|\).

## Why norms? {#motivation}

Norms and similarity measures are everywhere in pattern recognition: distances for nearest neighbours, losses for
regression, regularizers for learning. The aim of this chapter is a *geometric* picture: a norm deforms the space, so the
choice of norm changes the solution of an optimization problem, and a regularizer norm encodes prior knowledge (see
*Ridge = MAP* in [chapter 07](07_discriminant_analysis_2.md#ridge-map)).

*Slides: Motivation*

## Inner product, angle and cosine similarity {#cosine-similarity}

The inner product \(\boldsymbol x^T\boldsymbol y=\sum_i x_iy_i\) gives lengths, \(\|\boldsymbol x\|_2=\sqrt{\boldsymbol x^T\boldsymbol x}\)
(for \(\boldsymbol x=(3,4)^T\): 5), and angles:

\[
\cos\theta=\frac{\boldsymbol x^T\boldsymbol y}{\|\boldsymbol x\|_2\,\|\boldsymbol y\|_2}\in[-1,1] .
\]

For matrices the inner product is \(\langle\mathbf X,\mathbf Y\rangle=\operatorname{tr}(\mathbf X^T\mathbf Y)=\sum_{i,j}x_{ij}y_{ij}\),
which gives the Frobenius norm \(\|\mathbf X\|_F\). In \(\mathbb R^{100}\) we cannot draw angles -- we *define* them by the
formula above. This is only legal because of the **Cauchy–Schwarz inequality** \(|\boldsymbol x^T\boldsymbol y|\le\|\boldsymbol x\|_2\|\boldsymbol y\|_2\).
Its proof is one line: the squared distance \(q(t)=\|\boldsymbol x-t\boldsymbol y\|_2^2\) from \(\boldsymbol x\) to the line
through \(\boldsymbol y\) is never negative, also at the closest point \(t^*=\boldsymbol x^T\boldsymbol y/\|\boldsymbol y\|_2^2\).
Cauchy–Schwarz also gives the triangle inequality for \(L_2\). As a **similarity measure** the cosine ignores the lengths:
1 = same direction, 0 = perpendicular, \(-1\) = opposite. Normalize all vectors once, and the cosine is a plain inner product
(document retrieval, embedding search).

<div class="pr-demo" data-demo="08_norms/cosine"></div>

**Try this:**

1. Start values are the slide example: \(\cos\theta=0.78\), \(\theta=39^\circ\). Make \(\boldsymbol x\) twice as long: the cosine does
   not change.
2. Drag \(\boldsymbol x\) onto the line through \(\boldsymbol y\): the red height vanishes and Cauchy–Schwarz holds with equality.

*Slides: Inner Product, Inner Product (cont.), Geek Breaks "Cauchy–Schwarz (1/3)-(3/3)", Cosine Similarity*

## Norms and the L_p family {#lp-norms}

A function \(\|\cdot\|\) is a **norm** if it is nonnegative, definite (\(\|\boldsymbol x\|=0\) only for \(\boldsymbol x=\boldsymbol 0\)),
homogeneous (\(\|a\boldsymbol x\|=|a|\,\|\boldsymbol x\|\)) and fulfills the triangle inequality
\(\|\boldsymbol x+\boldsymbol y\|\le\|\boldsymbol x\|+\|\boldsymbol y\|\). The \(L_p\) norms for \(p\ge1\) are

\[
\|\boldsymbol x\|_p=\Big(\sum_{i=1}^d|x_i|^p\Big)^{1/p},\qquad
\|\boldsymbol x\|_1=\sum_i|x_i|,\quad \|\boldsymbol x\|_2=\Big(\sum_ix_i^2\Big)^{1/2},\quad \|\boldsymbol x\|_\infty=\max_i|x_i| .
\]

Why is the limit the maximum? With \(M=\max_i|x_i|\) the sum is squeezed: \(M\le\|\boldsymbol x\|_p\le d^{1/p}M\), and
\(d^{1/p}\to1\). For \(\boldsymbol x=(3,4)^T\): \(\|\boldsymbol x\|_1=7\), \(\|\boldsymbol x\|_2=5\), \(\|\boldsymbol x\|_4\approx4.28\),
\(\|\boldsymbol x\|_\infty=4\). All norms in \(\mathbb R^d\) are **equivalent**,
\(\|\boldsymbol x\|_\infty\le\|\boldsymbol x\|_2\le\|\boldsymbol x\|_1\le\sqrt d\|\boldsymbol x\|_2\le d\|\boldsymbol x\|_\infty\): they agree on
what is small, but not on which solution is best. The "\(L_0\) norm" counts non-zeros; it is not homogeneous, and for
\(0<p<1\) the formula breaks the triangle inequality.

<div class="pr-demo" data-demo="08_norms/lp-norms"></div>

**Try this:**

1. Move \(p\) from 1 to 16 for \(\boldsymbol x=(3,4)\): the norm falls from 7 towards 4, the largest entry takes over.
2. Press *Ties*: with equal entries \(\|\boldsymbol x\|_p=d^{1/p}M\) touches the upper bound -- the slowest convergence.

*Slides: Norms, Norms (cont.), Geek Breaks "Why the maximum? (1/3)-(3/3)"*

## Unit balls {#unit-balls}

The **unit ball** \(\mathcal B=\{\boldsymbol x:\|\boldsymbol x\|\le1\}\) of a norm determines it completely: by homogeneity, the
length of \(\boldsymbol x\) is the factor by which the ball must be scaled to reach \(\boldsymbol x\). In 2-D the \(L_\infty\) ball
is a square, \(L_2\) a disc (the only rotation-invariant one), \(L_1\) a diamond with **corners on the axes** -- where one
coordinate is exactly zero. For \(p<1\) the ball becomes a star with inward-curved edges, and \(L_0\) leaves only the
coordinate axes. A homogeneous function fulfills the triangle inequality exactly when its unit ball is **convex**: for
\(L_{0.5}\) the midpoint of \(\boldsymbol e_1\) and \(\boldsymbol e_2\) has length 2, and \(\|\boldsymbol e_1+\boldsymbol e_2\|_{0.5}=4>2\).

<div class="pr-demo" data-demo="08_norms/unit-balls"></div>

**Try this:**

1. Lower \(p\) from 8 to 1: the ball shrinks from almost a square to the diamond. Below 1 the chord turns red.
2. Drag \(\boldsymbol x\) along a fixed direction: the dashed scaled ball always passes through it.
3. Press *L₀*: the "ball" is only the two axes -- unbounded, and \(\|2\boldsymbol x\|_0=\|\boldsymbol x\|_0\).

*Slides: Unit Balls, Unit Balls (cont.), Why L_0.5 Is Not a Norm*

## The quadratic norm and the Mahalanobis distance {#quadratic-norm}

For a symmetric positive definite matrix \(\mathbf P\)

\[
\|\boldsymbol x\|_{\mathbf P}=\sqrt{\boldsymbol x^T\mathbf P\boldsymbol x}=\|\mathbf P^{1/2}\boldsymbol x\|_2 ,
\]

i.e. the \(L_2\) norm after a linear change of coordinates. Its unit ball is an ellipse whose axes point along the
eigenvectors of \(\mathbf P\), with semi-axes \(1/\sqrt{\lambda_i}\) -- a large eigenvalue gives a *short* axis. \(\mathbf P=\mathbf I\)
gives back \(L_2\); \(\mathbf P=\boldsymbol\Sigma^{-1}\) gives the **Mahalanobis distance** \(\|\boldsymbol x-\boldsymbol y\|_{\boldsymbol\Sigma^{-1}}\),
which measures distances in standard deviations (the exponent of the Gaussian in [chapter 06](06_discriminant_analysis.md)).
Every norm defines a distance \(\operatorname{dist}(\boldsymbol x,\boldsymbol y)=\|\boldsymbol x-\boldsymbol y\|\).

<div class="pr-demo" data-demo="08_norms/quadratic-norm"></div>

**Try this:**

1. Make \(\lambda_2\) large: the ellipse becomes short in that direction. A point there is "far" in the \(L_{\mathbf P}\) sense.
2. Set \(\lambda_1=\lambda_2=1\): both pictures coincide, \(\|\boldsymbol x\|_{\mathbf P}=\|\boldsymbol x\|_2\).

*Slides: Norms (cont.) (quadratic norm, notes), Unit Balls (cont.) (L_P ball)*

## The operator norm of a matrix {#operator-norm}

Vector norms induce matrix norms: \(\|\mathbf X\|_{p,q}=\sup\{\|\mathbf X\boldsymbol u\|_p:\|\boldsymbol u\|_q\le1\}\), the largest
factor by which \(\mathbf X\) can stretch a vector of length at most 1. For \(p=q=2\) this is the largest singular value,
\(\|\mathbf X\|_2=\sigma_{\max}(\mathbf X)=\sqrt{\lambda_{\max}(\mathbf X^T\mathbf X)}\): \(\mathbf X\) maps the unit circle to an
ellipse, and \(\sigma_{\max}\) is its longest semi-axis. Do not confuse it with the Frobenius norm, which is the root of the sum
of *all* squared singular values.

<div class="pr-demo" data-demo="08_norms/operator-norm"></div>

**Try this:** drag \(\boldsymbol u\) around the circle and watch \(\|\mathbf X\boldsymbol u\|_2\); it is largest at \(\boldsymbol v_1\), the top
eigenvector of \(\mathbf X^T\mathbf X\). Then make \(\mathbf X\) singular (e.g. both rows equal): the ellipse collapses to a line.

*Slides: Norms (cont.) (operator norm)*

## Least squares as a projection {#least-squares-projection}

The central problem of the rest of the chapter is \(\hat{\boldsymbol x}=\operatorname{argmin}_{\boldsymbol x}\|\mathbf A\boldsymbol x-\boldsymbol b\|\)
with \(\mathbf A\in\mathbb R^{m\times d}\) (careful: here \(\boldsymbol x\) is the unknown parameter vector). The residual is
\(\boldsymbol r=\mathbf A\boldsymbol x-\boldsymbol b\). For \(L_2\), setting the gradient of the quadratic
\(\boldsymbol x^T\mathbf A^T\mathbf A\boldsymbol x-2\boldsymbol b^T\mathbf A\boldsymbol x+\boldsymbol b^T\boldsymbol b\) to zero gives

\[
\hat{\boldsymbol x}=(\mathbf A^T\mathbf A)^{-1}\mathbf A^T\boldsymbol b .
\]

Geometrically, \(\mathbf A\boldsymbol x=x_1\boldsymbol a_1+\dots+x_d\boldsymbol a_d\) can only produce vectors in the **range**
(column space) of \(\mathbf A\). With more equations than unknowns \(\boldsymbol b\) usually lies outside. Least squares picks the
point of the range closest to \(\boldsymbol b\); its residual is perpendicular to every column, \(\mathbf A^T(\mathbf A\hat{\boldsymbol x}-\boldsymbol b)=\boldsymbol 0\)
(the *normal* equations), and \(\mathbf A\hat{\boldsymbol x}=\mathbf P\boldsymbol b\) with the projection matrix
\(\mathbf P=\mathbf A(\mathbf A^T\mathbf A)^{-1}\mathbf A^T\). Only \(L_2\) gives an orthogonal projection; other norms pick the
closest point in their own unit-ball geometry.

<div class="pr-demo" data-demo="08_norms/projection"></div>

**Try this:**

1. Move the slider \(x\): every other point on the line leaves a longer residual than \(\mathbf A\hat{\boldsymbol x}\).
2. Drag \(\boldsymbol b\) onto the line: it is in the range, the residual is zero.
3. Tick *closest points for L₁ and L_∞*: the diamond and the square touch the line at different points than the circle.

*Slides: Norm Dependent Linear Regression, Norm Dependent Linear Regression (cont.), Least-Squares Linear Regression,
Least-Squares Linear Regression (cont.), The Range of a Matrix, Least Squares as a Projection, Least Squares as a Projection (cont.)*

## Linear programs {#linear-programs}

A **linear program** minimizes a linear cost under linear inequality constraints,
\(\min\ \boldsymbol c^T\boldsymbol z\) subject to \(\mathbf G\boldsymbol z\preceq\boldsymbol h\). Each constraint keeps a
half-space, so the feasible set is a polygon (polytope); if an optimum exists, one lies at a corner. Simplex and
interior-point methods solve LPs with thousands of unknowns reliably -- which is why it pays to write \(L_1\) and \(L_\infty\)
regression as LPs.

<div class="pr-demo" data-demo="08_norms/lp"></div>

**Try this:**

1. The slide example \(\boldsymbol c=(-1,-2)^T\) has its optimum \(-7\) at the corner \((1,3)\).
2. Turn \(-\boldsymbol c\) to 45°: the cost lines are parallel to an edge and the whole edge is optimal.

*Slides: Linear Programs (LP)*

## Chebyshev and L1 regression {#chebyshev-l1}

Minimizing the largest residual (**Chebyshev**, minimax) becomes an LP with one extra unknown \(r\):

\[
\min\ r\quad\text{subject to}\quad -r\boldsymbol 1\preceq\mathbf A\boldsymbol x-\boldsymbol b\preceq r\boldsymbol 1 .
\]

Minimizing the **sum of absolute residuals** uses one bound per residual: \(\min\ \boldsymbol 1^T\boldsymbol r\) subject to
\(-\boldsymbol r\preceq\mathbf A\boldsymbol x-\boldsymbol b\preceq\boldsymbol r\). With a single unknown and measurements
\(\boldsymbol b=(0,1,3)^T\) the three norms give three answers: \(L_\infty\) the midrange 1.5, \(L_1\) the median 1, \(L_2\) the
mean 4/3.

<div class="pr-demo" data-demo="08_norms/median"></div>

**Try this:**

1. Press *Add an outlier at 4.2* and drag it further right: the midrange follows it, the median barely moves.
2. Use an even number of measurements: the \(L_1\) sum has a flat bottom -- the solution is not unique.

*Slides: Chebyshev Linear Regression, Chebyshev Linear Regression (cont.), Sum of Absolute Residuals*

## Three norms, three lines {#three-lines}

On the same data the norms fit different lines, and they react very differently to an outlier. \(L_2\) squares the outlier's
residual and tilts the whole line; \(L_1\) behaves like a median and nearly ignores it (**robust**); \(L_\infty\) lets the worst
point dictate everything. \(L_2\) fits Gaussian noise, \(L_1\) data with outliers, \(L_\infty\) bounded errors such as
manufacturing tolerances. The Huber penalty (see below) is a compromise.

<div class="pr-demo" data-demo="08_norms/line-fit"></div>

**Try this:**

1. Compare with the slide: \(L_2\) slope 0.69 / intercept 0.69, \(L_1\) 0.48 / 1.13, \(L_\infty\) 0.55 / 2.63 (max. residual 2.03).
2. Drag the outlier back onto the true line: all three fits come close together.
3. Switch on *Huber* and vary \(a\): small \(a\) behaves like \(L_1\), large \(a\) like \(L_2\).

*Slides: Three Norms, Three Lines*

## Ridge and lasso: balls touching contours {#ridge-lasso-balls}

Now the norm moves from the residual to the parameters:

\[
\text{ridge: }\min\ \tfrac12\|\mathbf A\boldsymbol x-\boldsymbol b\|_2^2+\tfrac\lambda2\|\boldsymbol x\|_2^2,\qquad
\text{lasso: }\min\ \tfrac12\|\mathbf A\boldsymbol x-\boldsymbol b\|_2^2+\lambda\|\boldsymbol x\|_1 .
\]

Each penalized problem is equivalent to minimizing the data term inside a ball \(\|\boldsymbol x\|\le t\) (larger \(\lambda\),
smaller \(t\)). The solution is where the growing contour lines of the data term around the least-squares solution
\(\hat{\boldsymbol x}\) first touch the ball. The \(L_2\) ball is round: both coefficients shrink, none becomes zero. The \(L_1\)
diamond has corners that stick out, so the contours usually hit a corner first -- a **sparse** solution (Tibshirani 1996).

<div class="pr-demo" data-demo="08_norms/ridge-lasso"></div>

**Try this:**

1. Increase \(\lambda\): the ridge path (gray) runs straight to the origin, the lasso path bends onto the \(x_1\)-axis -- then
   \(x_2=0\) exactly.
2. Drag \(\hat{\boldsymbol x}\) close to the diagonal: the lasso keeps both coefficients longer.
3. Make the columns correlated with \(\rho\): the contours become ellipses, and the touching point moves.

*Slides: Ridge Regression and Unit Balls, Lasso and Unit Balls*

## Soft thresholding vs. shrinkage {#soft-thresholding}

With an orthonormal design (\(\mathbf A^T\mathbf A=\mathbf I\)) the data term is \(\frac12\|\boldsymbol x-\hat{\boldsymbol x}_{\mathrm{LS}}\|_2^2\)
plus a constant, and every coefficient can be optimized on its own: \(f(x)=\frac12(x-\hat x_{\mathrm{LS}})^2+\text{penalty}(x)\).

\[
\text{ridge: }\hat x=\frac{\hat x_{\mathrm{LS}}}{1+\lambda},\qquad
\text{lasso: }\hat x=\begin{cases}\hat x_{\mathrm{LS}}-\lambda & \hat x_{\mathrm{LS}}>\lambda\\ 0 & |\hat x_{\mathrm{LS}}|\le\lambda\\ \hat x_{\mathrm{LS}}+\lambda & \hat x_{\mathrm{LS}}<-\lambda\end{cases}
\]

Ridge **shrinks** every coefficient by the same factor; the lasso **soft-thresholds**: the kink of \(|x|\) at zero catches the
minimum whenever \(|\hat x_{\mathrm{LS}}|\le\lambda\). Small coefficients become exactly 0 (variable selection), large ones are
biased by the constant \(\lambda\) -- the algebraic face of the diamond corner.

<div class="pr-demo" data-demo="08_norms/soft-threshold"></div>

**Try this:**

1. With \(\lambda=\frac12\), \(\hat x_{\mathrm{LS}}=1.5\) gives the lasso value 1; move \(\hat x_{\mathrm{LS}}\) to 0.3: the minimum jumps into the kink at 0.
2. Increase \(\lambda\) and watch the orange dead band on the right grow.

*Slides: Soft Thresholding vs. Shrinkage, Soft Thresholding vs. Shrinkage (cont.)*

## Compressed sensing {#compressed-sensing}

With fewer measurements than unknowns (\(m<d\)) infinitely many \(\boldsymbol x\) fit \(\mathbf A\boldsymbol x=\boldsymbol b\) exactly;
the data alone cannot decide. The norm we minimize is our prior. The minimum-\(L_2\) solution
\(\mathbf A^T(\mathbf A\mathbf A^T)^{-1}\boldsymbol b\) spreads the signal over all entries. **Basis pursuit**,

\[
\min\ \|\boldsymbol x\|_1\quad\text{subject to}\quad\mathbf A\boldsymbol x=\boldsymbol b ,
\]

is an LP and recovers an \(S\)-sparse vector exactly from about \(C\,S\log(d/S)\) random measurements (Candès, Romberg, Tao;
Donoho 2006) -- with a sharp phase transition in \(m\). Application: MRI from partial \(k\)-space data, i.e. shorter scans.

<div class="pr-demo" data-demo="08_norms/compressed-sensing"></div>

**Try this:**

1. Default (\(d=30\), \(S=3\), \(m=10\)): the \(L_2\) solution has 30 non-zeros, the \(L_1\) solution is exactly the true vector.
2. Lower \(m\) to 8 and 6: \(L_1\) fails. Press *Run 100 trials* for \(m=6, 10, 16\) and compare with the phase transition of
   the slide (about 10 %, 60 %, 100 %).
3. Increase \(S\): more measurements are needed.

*Slides: Compressed Sensing, Compressed Sensing (cont.), Geek Breaks "Compressed sensing (1/3)-(3/3)"*

## Penalty functions and noise models {#penalty-functions}

Generalizing from norms, the **penalty function approximation problem** minimizes \(\sum_i\phi(r_i)\) with
\(\boldsymbol r=\mathbf A\boldsymbol x-\boldsymbol b\). If \(\phi\) is convex, the whole problem is convex. Besides \(|r|\) and
\(r^2\) (relative to \(|r|=1\), \(L_1\) charges small residuals more and large ones less than \(L_2\)) the slides show

- the **log barrier** \(-a^2\log(1-(r/a)^2)\) for \(|r|<a\): like \(r^2\) near 0, infinite at \(|r|=a\) (bounded noise);
- the **dead zone** \(\max(0,|r|-a)\): tolerances cost nothing (the \(\epsilon\)-insensitive loss of support vector regression);
- the **large error** penalty \(\min(r^2,a^2)\): very robust, but *not convex*;
- the **Huber** function: \(r^2\) for \(|r|\le a\), \(a(2|r|-a)\) beyond -- smooth, convex and robust.

Why these shapes? With independent residuals of density \(p\), maximum likelihood maximizes \(\prod_ip(r_i)\), i.e. minimizes
\(\sum_i\phi(r_i)\) with \(\phi(r)=-\log p(r)\). Gaussian noise gives \(r^2/(2\sigma^2)\) (least squares), Laplace noise
\(|r|/s\) (\(L_1\)). The same holds for the parameters: ridge = Gaussian prior, lasso = Laplace prior.

<div class="pr-demo" data-demo="08_norms/penalties"></div>

**Try this:**

1. Switch on all penalties. Which ones are convex? Which one charges an outlier at \(r=3\) the most, which one the least?
2. Set the residual to 5 and look at the right plot in both views: the Gaussian charges 12.5, the Laplace only 7.1 -- heavy
   tails make outliers "expected".

*Slides: Penalty Function, Penalty Function (cont.), Penalty Functions (cont.), Geek Breaks "Penalty = noise model (1/3)-(3/3)", Lessons Learned*

## Check your understanding

??? question "What is the difference between the L_p norm (p ≥ 1) and the quadratic L_P norm?"
    \(L_p\) treats the coordinates one by one and is not rotation invariant (except \(p=2\)). \(L_{\mathbf P}\) is the \(L_2\) norm
    after the linear map \(\mathbf P^{1/2}\); its unit ball is an ellipse along the eigenvectors of \(\mathbf P\).

??? question "What do the unit balls of L∞, L4, L2, L1, L0.5 and L0 look like?"
    Square, rounded square, disc, diamond, a star with inward-curved edges, and only the coordinate axes. The last two are
    not convex, so they are not norms.

??? question "Why is L1 regression more robust than least squares?"
    \(L_1\) charges large residuals only linearly, \(L_2\) quadratically; one outlier therefore pulls an \(L_2\) fit much more.
    For one unknown, \(L_1\) gives the median and \(L_2\) the mean.

??? question "Why does the lasso produce exact zeros and ridge does not?"
    The \(L_1\) ball has corners on the axes, and the penalty \(\lambda|x|\) has a kink at 0 that catches the minimum whenever
    \(|\hat x_{\mathrm{LS}}|\le\lambda\) (soft thresholding). The \(L_2\) penalty is smooth and only scales coefficients by
    \(1/(1+\lambda)\).

??? question "What is the benefit of L1 over L2 for sparse, underdetermined problems?"
    Among the infinitely many exact solutions, minimum \(L_1\) picks a sparse one and -- with enough random measurements --
    exactly the true sparse vector, while being a convex problem (an LP), unlike \(L_0\).

??? question "Which property of a penalty function is of special interest, and why do we need different ones?"
    Convexity: then every local minimum is global and efficient solvers exist. Different penalties encode different noise
    models (Gaussian, Laplace, bounded) and different robustness to outliers.
