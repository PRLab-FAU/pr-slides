# 11 · Optimization

<div class="slide-links" markdown>
[Slides (PDF)](../slides/11_optimization.pdf){ .btn } [Slides (PowerPoint)](../slides/11_optimization.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - For a convex function every local minimum is global, and \(\nabla f(\boldsymbol x^*) = \boldsymbol 0\) is necessary and
      sufficient for the minimum.
    - Descent methods iterate \(\boldsymbol x^{(k+1)} = \boldsymbol x^{(k)} + t^{(k)}\Delta\boldsymbol x^{(k)}\); the step
      length decides between slow progress, overshooting and stalling, and backtracking (Armijo) adapts it.
    - Gradient descent zig-zags in narrow valleys; the condition number \(\kappa\) of the Hessian predicts how slow it is.
    - Steepest descent depends on the norm: \(L_2\) gives gradient descent, \(L_1\) coordinate descent, \(L_{\mathbf P}\)
      preconditioning \(-\mathbf P^{-1}\nabla f\), and the Hessian norm Newton's method.
    - Newton's method doubles the correct digits per step near the optimum but needs damping far away; momentum is a cheap
      way to damp the zig-zag.

## Motivation {#motivation}

Training a classifier almost always means minimizing a loss. Optimization has many faces -- discrete and combinatorial
optimization, genetic algorithms, linear programming, constrained and unconstrained problems. This chapter is a refresher on
gradient-based methods for differentiable, (nearly) convex problems without constraints; constraints follow in
Optimization II. Discrete, combinatorial or genetic methods can handle highly non-convex problems, but at a much higher
cost.

*Slides: Motivation*

## Convexity {#convexity}

A function \(f:\mathbb R^d\to\mathbb R\) on a convex domain is **convex** if for all \(\boldsymbol x, \boldsymbol y\) and
\(0\le\theta\le 1\)

\[
f(\theta\boldsymbol x + (1-\theta)\boldsymbol y) \le \theta f(\boldsymbol x) + (1-\theta) f(\boldsymbol y):
\]

the chord between \((\boldsymbol x, f(\boldsymbol x))\) and \((\boldsymbol y, f(\boldsymbol y))\) lies above the graph
("a bowl that holds water"). \(f\) is concave if \(-f\) is convex. The main reason to like convex functions: **every local
minimum is a global minimum**. A set is convex if it contains the line segment between any two of its points.

The definition is tedious to check, but there are shortcuts. *Tangent test:* a differentiable \(f\) is convex iff every
tangent plane lies below the graph, \(f(\boldsymbol y)\ge f(\boldsymbol x) + \nabla f(\boldsymbol x)^T(\boldsymbol y -
\boldsymbol x)\) -- so a flat tangent proves a global minimum. *Curvature test:* a twice differentiable \(f\) is convex iff
the Hessian is positive semi-definite everywhere, \(\boldsymbol u^T\nabla^2 f(\boldsymbol x)\boldsymbol u\ge 0\) (in 1-D:
\(f''\ge 0\)); least squares \(\|\mathbf A\boldsymbol x - \boldsymbol b\|_2^2\) has Hessian \(2\mathbf A^T\mathbf A\) and is
convex. *Building blocks:* affine functions and norms are convex, and non-negative weighted sums, pointwise maxima (e.g. the
hinge \(\max(0, 1-z)\)) and compositions with affine maps keep convexity -- the minimum of convex functions does not.
*Jensen's inequality:* reading \(\theta\) as a probability, \(f(E[\boldsymbol x])\le E[f(\boldsymbol x)]\) for convex \(f\),
and the reverse for concave \(f\) such as \(\log\) -- the bound behind the EM algorithm.

<div class="pr-demo" data-demo="11_optimization/convexity"></div>

**Try this:**

1. On \(x^4 - 3x^2 + x\) keep \(x = -1\), \(y = 1\): the chord runs below the graph, and a descent method started on the right
   is trapped in the local minimum near \(1.13\). Turn on *shade f″ < 0*: the region \(|x| < 0.71\) curves downwards.
2. On the parabola of the slide (\(x = -2.5\), \(y = 2\), \(\theta = 0.4\)) the gap is \(1.46\ge 0\). No placement of the points
   makes it negative; the tangent at \(x\) always stays below the graph.
3. Choose \(\log x\) with \(x = 1\), \(y = 3\), \(\theta = 0.5\): \(E[\log x] = 0.55 \le \log E[x] = 0.69\). Also try the
   minimum of two parabolas -- two convex pieces, but not convex.

*Slides: Convexity, Convexity (cont.), Geek Breaks "Spotting convexity (1/4) The tangent test", "(2/4) The curvature test",
"(3/4) Building blocks", "(4/4) Jensen's inequality"*

## The unconstrained problem {#unconstrained-optimization}

We look for \(\boldsymbol x^* = \operatorname{argmin}_{\boldsymbol x} f(\boldsymbol x)\) for a convex, twice differentiable
\(f:\mathbb R^d\to\mathbb R\) (once differentiable is enough for gradient methods; the second derivatives, the curvature,
are used by Newton's method). For such functions \(\nabla f(\boldsymbol x^*) = \boldsymbol 0\) is necessary **and**
sufficient for the minimum. In simple cases (least squares) we solve this in closed form; in general we iterate from a start
\(\boldsymbol x^{(0)}\),

\[
\boldsymbol x^{(k+1)} = g(\boldsymbol x^{(k)}),
\]

and stop when \(\|\boldsymbol x^{(k+1)} - \boldsymbol x^{(k)}\| < \epsilon\). For gradient steps this works because the
gradient, and with it the step, shrinks near the optimum. A small step does not always mean that we are close, though --
see the halving step length below.

*Slides: Unconstrained Optimization, Unconstrained Optimization (cont.)*

## Descent directions and the Taylor approximation {#descent-directions}

Descent methods use the update \(\boldsymbol x^{(k+1)} = \boldsymbol x^{(k)} + t^{(k)}\Delta\boldsymbol x^{(k)}\) with a
search direction \(\Delta\boldsymbol x\) and a step length \(t\). The direction must go downhill,
\(\nabla f(\boldsymbol x)^T\Delta\boldsymbol x < 0\): every direction within \(90^\circ\) of \(-\nabla f\) decreases \(f\) for
a small enough \(t\). The reason is the Taylor approximation along the ray,

\[
f(\boldsymbol x + t\Delta\boldsymbol x) \approx f(\boldsymbol x) + t\,\nabla f(\boldsymbol x)^T\Delta\boldsymbol x +
\tfrac12 t^2\,\Delta\boldsymbol x^T\nabla^2 f(\boldsymbol x)\Delta\boldsymbol x:
\]

for small \(t\) the negative linear term wins, for large \(t\) the curvature term takes over. The generic algorithm: choose a
descent direction, find \(t\) by a line search, update, repeat.

<div class="pr-demo" data-demo="11_optimization/descent-dirs"></div>

**Try this:**

1. Drag the tip of \(\Delta\boldsymbol x\) out of the shaded half-plane: it turns red, and \(\varphi(t)\) starts upwards.
2. Point \(\Delta\boldsymbol x\) along \(-\nabla f\): it does not aim at the minimum \(\boldsymbol x^*\) -- the gradient is
   perpendicular to the level set, not directed at the centre.
3. Switch to the non-quadratic function: the first order approximation is only good for small \(t\), the second order one a
   little further. For the quadratic, the green parabola is exact.

*Slides: Descent Methods, Descent Directions, Taylor Approximation, Descent Methods (cont.)*

## The step length {#step-size}

Exact line search, \(t^* = \operatorname{argmin}_{t\ge 0} f(\boldsymbol x + t\Delta\boldsymbol x)\), is a full 1-D
optimization in every iteration and rarely used. Simpler rules can go wrong, as three gradient steps on \(f(x) = x^2/2\)
from \(x^{(0)} = 5\) show, where \(x^{(k+1)} = (1 - t^{(k)})\,x^{(k)}\):

- \(t = 0.25\): factor \(0.75\) per step, big progress first, then many small steps (\(x^{(18)} = 0.028\)) -- the shape of a
  typical training loss curve.
- \(t = 1.9\): factor \(-0.9\), every step overshoots; \(f\) drops only by \(0.81\) per step. Any \(t > 2\) diverges.
- \(t^{(k+1)} = t^{(k)}/2\) from \(t^{(0)} = 0.5\): the step lengths sum to \(1\), so the iterates travel only a finite distance
  and get stuck at \(x\approx 1.444\), far from \(x^* = 0\).

<div class="pr-demo" data-demo="11_optimization/step-size"></div>

**Try this:**

1. Find the fixed \(t\) that reaches the minimum in one step. Why does it exist for this \(f\)?
2. Set \(t = 1.9\) and 24 iterations: the zig-zag of the slide. Then try \(t = 2\) and \(t = 2.1\).
3. With halving, increase \(t^{(0)}\) to \(1.5\): the iterates still stall -- but at a different place. Decreasing step lengths
   must not decrease too fast.

*Slides: Line Search Methods, Line Search Methods (cont.) (three examples)*

## Backtracking line search {#backtracking}

The Armijo-Goldstein rule accepts a step once \(f\) really drops by at least a fraction \(\alpha\) of the decrease
predicted by the tangent. Start with \(t = 1\) and shrink by \(\beta\):

\[
\textbf{while}\ \ f(\boldsymbol x + t\Delta\boldsymbol x) > f(\boldsymbol x) + \alpha\,t\,\nabla f(\boldsymbol x)^T\Delta\boldsymbol x
\ \ \textbf{do}\ \ t := \beta t ,
\]

with \(0 < \alpha < 0.5\) and \(0 < \beta < 1\) (typical: \(\alpha\) between 0.01 and 0.3, \(\beta\) between 0.1 and 0.8). The
tangent itself is too optimistic -- for convex \(f\) it lies below the curve -- so the relaxed line with slope reduced by
\(\alpha\) is used. It is a loop inside the loop, and each trial costs one evaluation of \(f\), usually far less than the
iterations it saves.

<div class="pr-demo" data-demo="11_optimization/armijo"></div>

**Try this:**

1. The default is the example of the slide *Quadratic convergence (3/3)*: Newton direction for \(\sqrt{1+x^2}\) at
   \(x = 1.5\), \(\alpha = 0.25\), \(\beta = 0.5\). \(t = 1\) and \(t = 0.5\) are rejected, \(t = 0.25\) gives \(x = 0.28\).
2. Increase \(\alpha\) towards \(0.5\): the red line gets steeper and the acceptable band shrinks.
3. Choose \(x^2/2\) with the gradient direction: \(t = 1\) jumps exactly to the minimum and is accepted at once.

*Slides: Backtracking Line Search, Backtracking Line Search (cont.)*

## Gradient descent and narrow valleys {#gradient-descent}

The natural direction is the negative gradient, \(\Delta\boldsymbol x = -\nabla f(\boldsymbol x)\); in machine learning \(t\)
is called the learning rate. It is the steepest direction only if step lengths are measured with the \(L_2\) norm, and it
does not point at the minimum in general. On \(f(\boldsymbol x) = \frac12\boldsymbol x^T\mathbf Q\boldsymbol x\) with
\(\mathbf Q = \operatorname{diag}(1, \kappa)\) the level sets are ellipses with axis ratio \(\sqrt\kappa\), and the gradient
points across the valley. With exact line search \(t = \boldsymbol g^T\boldsymbol g/(\boldsymbol g^T\mathbf Q\boldsymbol g)\)
each new gradient is perpendicular to the old direction: a zig-zag. From the worst start \((\kappa, 1)^T\) one step gives
\(r(\kappa, -1)^T\) with \(r = (\kappa-1)/(\kappa+1)\), so the error \(f - f^*\) shrinks only by

\[
r^2 = \Big(\frac{\kappa-1}{\kappa+1}\Big)^2 \quad\text{per step},\qquad
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}\ \text{(condition number of the Hessian)}.
\]

For \(\kappa = 10\) that is \(0.67\) (about 6 steps per correct digit), for \(\kappa = 1000\) about 576 steps per digit. Features
in metres (spread 0.1) and centimetres (spread 10) give \(\kappa\approx 10^4\). Remedies: standardize the features,
precondition, or use Newton's method.

<div class="pr-demo" data-demo="11_optimization/narrow-valley"></div>

**Try this:**

1. With \(\kappa = 10\) and start \((10, 1)\) the first step shrinks \(f\) by exactly \(0.669\), as on the slide. Drag the start
   onto an axis: then one step suffices.
2. Increase \(\kappa\) to 100 and drag the start to \((10, 0.1)\), the worst case \((\kappa, 1)/10\): count the steps.
3. Switch to Newton: one step for every start and every \(\kappa\).

*Slides: Gradient Descent Methods, Gradient Descent Methods (cont.), Gradient Descent in a Narrow Valley, Geek Breaks
"Narrow valleys (1/3) The condition number", "(2/3) One step, computed", "(3/3) What it costs, what helps"*

## Steepest descent in different norms {#steepest-descent}

The normalized steepest descent direction is the unit vector with the largest decrease of the linear approximation
\(f(\boldsymbol x + \boldsymbol u)\approx f(\boldsymbol x) + \nabla f(\boldsymbol x)^T\boldsymbol u\):

\[
\Delta\boldsymbol x = \operatorname{argmin}_{\boldsymbol u}\{\nabla f(\boldsymbol x)^T\boldsymbol u : \|\boldsymbol u\| = 1\}.
\]

What "unit" means depends on the norm, and so does the direction:

- \(L_2\) (circle): \(\Delta\boldsymbol x\) is along \(-\nabla f\) -- gradient descent.
- \(L_1\) (diamond): a corner, \(\Delta\boldsymbol x = -\operatorname{sgn}(\partial f/\partial x_i)\,\boldsymbol e_i\) for the
  component \(i\) with the largest \(|\partial f/\partial x_i|\) -- **coordinate descent**. Each step is a cheap 1-D problem,
  the standard solver for the lasso.
- \(L_\infty\) (square): a corner, \(\Delta\boldsymbol x = -\operatorname{sgn}(\nabla f)\) componentwise -- all coordinates move
  by the same amount.
- \(L_{\mathbf P}\), \(\|\boldsymbol u\|_{\mathbf P} = (\boldsymbol u^T\mathbf P\boldsymbol u)^{1/2}\) (ellipse):
  \(\Delta\boldsymbol x = -\mathbf P^{-1}\nabla f\), next section.

<div class="pr-demo" data-demo="11_optimization/steepest"></div>

**Try this:**

1. With \(L_1\), drag \(-\nabla f\) around the circle: \(\Delta\boldsymbol x\) jumps between the four corners. The path on the
   right is the axis-parallel staircase of the slide *Coordinate Descent in Pictures*.
2. Compare the step counts in the bar chart: the axes are not the eigen-directions of \(\mathbf Q\), so \(L_1\) and \(L_2\)
   both need many steps.
3. Choose \(L_{\mathbf P}\) with \(\mathbf P\) = Hessian: the ellipse fits the level sets and one step reaches the minimum.

*Slides: Steepest Descent Methods, Steepest Descent Methods (cont.), \(L_2\)-Norm, \(L_1\)-Norm, \(L_1\)-Norm (cont.),
Coordinate Descent in Pictures, \(L_\infty\)-Norm, \(L_{\mathbf P}\)-Norm*

## Preconditioning {#preconditioning}

The \(L_{\mathbf P}\) problem becomes an \(L_2\) problem after the change of variables \(\boldsymbol x' = \mathbf P^{1/2}
\boldsymbol x\), \(\boldsymbol u' = \mathbf P^{1/2}\boldsymbol u\) (as in the whitening of LDA): then
\(\|\boldsymbol u\|_{\mathbf P} = \|\boldsymbol u'\|_2\), the ellipse becomes a circle, and
\(f'(\boldsymbol x') = f(\mathbf P^{-1/2}\boldsymbol x')\). Gradient descent in the new coordinates and the chain rule give
\(\Delta\boldsymbol x' = -\mathbf P^{-1/2}\nabla f(\boldsymbol x)\), and back-transformed

\[
\Delta\boldsymbol x = \mathbf P^{-1/2}\Delta\boldsymbol x' = -\mathbf P^{-1}\nabla f(\boldsymbol x).
\]

If \(\mathbf P\) matches the Hessian, the level sets become circles and one step suffices -- that is Newton's method. But
preconditioning is not free: a dense \(\mathbf P\) needs \(d^2\) numbers and about \(d^3\) operations to invert. For
\(d = 10^6\) parameters that is 4 TB; for \(10^{12}\) parameters \(\mathbf P\) cannot even be stored. A diagonal
\(\mathbf P\) (rescaling each feature) costs only \(d\) numbers.

<div class="pr-demo" data-demo="11_optimization/preconditioning"></div>

**Try this:**

1. Slide example: at \(\boldsymbol x = (1, -1)^T\) the gradient is \((2, 0)^T\) and misses the minimum; \(-\mathbf P^{-1}\nabla f
   = -\boldsymbol x\) hits it.
2. Choose *P = diag(H)*: the cheap diagonal preconditioner lowers the condition number from \(5.83\) to \(3.73\), not to 1.
3. Choose the Hessian *diag(1, 10)*: here the diagonal preconditioner is already perfect. For which Hessians is that true?

*Slides: \(L_{\mathbf P}\)-Norm (cont.) (three slides), Preconditioning in Pictures, Preconditioning Is Not Free*

## Newton's method {#newton}

Newton approximates \(f\) at the current point by its second order Taylor polynomial and jumps to its minimum. Setting the
gradient of the model to zero, \(\nabla f(\boldsymbol x) + \nabla^2 f(\boldsymbol x)\Delta\boldsymbol x = \boldsymbol 0\),
gives the Newton step

\[
\Delta\boldsymbol x = -\big(\nabla^2 f(\boldsymbol x)\big)^{-1}\nabla f(\boldsymbol x)
\]

(in practice one solves the linear system). This is steepest descent in the \(L_{\mathbf P}\) norm with
\(\mathbf P = \nabla^2 f(\boldsymbol x)\) -- a preconditioner that adapts to the local curvature and changes with
\(\boldsymbol x\). **Damped Newton** adds a line search (backtracking from \(t = 1\)) because far from the minimum the
quadratic model can be poor.

<div class="pr-demo" data-demo="11_optimization/newton"></div>

**Try this:**

1. At the slide's point \(\boldsymbol x = (-1, 0.7)^T\): \(\nabla f = (0.299, 8.033)^T\), so \(-\nabla f\) points almost
   straight down, while the Newton step \((0.877, -0.607)^T\) lands at \((-0.123, 0.093)^T\), close to \(\boldsymbol x^*\).
2. Compare the step counts of the two paths for different starts.
3. Watch the orange ellipse while you drag: the local Hessian norm changes its shape from point to point.

*Slides: Newton's Method, Newton's Method (cont.) (two slides), Newton vs. Gradient Descent, Damped Newton's Method*

## Quadratic convergence {#quadratic-convergence}

In 1-D, Newton for minimization is Newton's root finding applied to \(f'\):
\(x_{k+1} = x_k - f'(x_k)/f''(x_k)\). For \(f(x) = x^3/3 - 2x\) this is Heron's method for \(\sqrt 2\),
\(x_{k+1} = \frac12(x_k + 2/x_k)\): \(1, 1.5, 1.416667, 1.4142157, \dots\) The error obeys \(e_{k+1} = e_k^2/(2x_k)\), so the
number of correct digits doubles in every step, while gradient descent adds a fixed number of digits per step. This needs
a positive second derivative at the minimum: for \(0.001x^4\) each Newton step only multiplies \(x\) by \(2/3\). And far
from the minimum the full step can diverge: for \(\sqrt{1+x^2}\) the Newton step is \(x_{k+1} = -x_k^3\), which explodes from
\(x_0 = 1.5\) -- damping fixes it, and near the optimum the full step returns by itself.

<div class="pr-demo" data-demo="11_optimization/newton-1d"></div>

**Try this:**

1. Heron from \(x_0 = 1\): press *Step* and count the correct digits of \(\sqrt 2 = 1.41421356237\dots\)
2. Choose \(\sqrt{1+x^2}\) and step from \(x_0 = 0.5\), then from \(x_0 = 1.5\). Turn on *damped*: \(0.28, -0.022, 10^{-5}, \dots\)
3. Choose \(0.001x^4\): Newton converges only linearly (factor \(2/3\)) because \(f''(0) = 0\).

*Slides: Geek Breaks "Quadratic convergence (1/3) Newton in one dimension", "(2/3) Digits double", "(3/3) Why damping is
needed"*

## Outlook: momentum and Adam {#momentum}

Newton and dense preconditioning are too expensive for many parameters. A cheap idea is to average the recent steps,
heavy-ball **momentum** (Polyak 1964):

\[
\boldsymbol x^{(k+1)} = \boldsymbol x^{(k)} - t\,\nabla f(\boldsymbol x^{(k)}) + \beta\,(\boldsymbol x^{(k)} - \boldsymbol x^{(k-1)}).
\]

In the narrow valley the components across the valley alternate in sign and cancel, the components along the valley add
up. **Adam** (Kingma and Ba, 2014) combines momentum with one adaptive step size per coordinate, a cheap diagonal
preconditioner.

<div class="pr-demo" data-demo="11_optimization/momentum"></div>

**Try this:**

1. With the default values (\(\kappa = 10\)) compare \(f\) after 10 steps: \(0.99\) for gradient descent vs. \(0.006\) for
   momentum, as on the slide.
2. Set \(\beta = 0\): momentum becomes gradient descent with step \(t\). Then increase \(\beta\) towards \(0.9\): too much
   momentum overshoots and spirals.
3. Increase \(\kappa\) to 100 and press *Optimal values*: the gap between the two methods grows (roughly \(\kappa\) vs.
   \(\sqrt\kappa\) steps per digit).

*Slides: Outlook: Momentum and Adam, Lessons Learned*

## Check your understanding

??? question "What is the general formulation of an unconstrained optimization problem, and when is \(\nabla f = \boldsymbol 0\) sufficient?"
    \(\boldsymbol x^* = \operatorname{argmin}_{\boldsymbol x} f(\boldsymbol x)\) over all \(\boldsymbol x\in\mathbb R^d\).
    For convex differentiable \(f\), \(\nabla f(\boldsymbol x^*) = \boldsymbol 0\) is necessary and sufficient, because every
    tangent plane lies below the graph.

??? question "Why do we need a line search in gradient descent?"
    A fixed step can be too small (slow), too large (overshooting or divergence), or a shrinking schedule can stop far from
    the minimum. A line search adapts the step to the function along the current direction.

??? question "What is the Armijo-Goldstein line search?"
    Start with \(t = 1\); while \(f(\boldsymbol x + t\Delta\boldsymbol x) > f(\boldsymbol x) + \alpha t\nabla f(\boldsymbol
    x)^T\Delta\boldsymbol x\), set \(t := \beta t\). It accepts the first step that achieves at least the fraction \(\alpha\)
    of the decrease predicted by the tangent.

??? question "What are the steepest descent directions for the \(L_2\), \(L_1\), \(L_\infty\) and \(L_{\mathbf P}\) norms?"
    \(L_2\): \(-\nabla f\). \(L_1\): \(-\operatorname{sgn}(\partial f/\partial x_i)\boldsymbol e_i\) for the largest gradient
    component (coordinate descent). \(L_\infty\): \(-\operatorname{sgn}(\nabla f)\). \(L_{\mathbf P}\): \(-\mathbf P^{-1}\nabla f\).

??? question "How are coordinate descent, preconditioning and Newton's method related?"
    All three are steepest descent methods: in the \(L_1\) norm, in a fixed \(L_{\mathbf P}\) norm, and in the \(L_{\mathbf P}\)
    norm with \(\mathbf P\) = the Hessian at the current point.

??? question "What does the condition number tell us about gradient descent?"
    \(\kappa = \lambda_{\max}/\lambda_{\min}\) of the Hessian measures how narrow the valley is. With exact line search the
    error shrinks at worst by \(((\kappa-1)/(\kappa+1))^2\) per step, so the number of steps per correct digit grows
    roughly like \(0.58\,\kappa\).
