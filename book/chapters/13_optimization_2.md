# 13 · Duality in Optimization

<div class="slide-links" markdown>
[Slides (PDF)](../slides/13_optimization_2.pdf){ .btn } [Slides (PowerPoint)](../slides/13_optimization_2.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - The Lagrangian adds every constraint, weighted by a multiplier, to the objective; the dual function
      \(g(\boldsymbol\lambda,\boldsymbol\nu)=\inf_{\boldsymbol x}L\) is always concave.
    - Weak duality: \(g(\boldsymbol\lambda,\boldsymbol\nu)\le p^*\) for every \(\boldsymbol\lambda\succeq 0\) -- for any problem, convex or not.
    - The dual problem looks for the best lower bound \(d^*\); the gap \(p^*-d^*\ge0\) is zero under strong duality, e.g. for
      convex problems with a strictly feasible point (Slater) -- or with affine constraints, as in SVMs.
    - The KKT conditions (feasibility, \(\boldsymbol\lambda\succeq0\), complementary slackness, zero gradient) characterize the
      optimum; a multiplier is the price of its constraint.

## The primal problem {#primal-problem}

All constrained problems of this chapter are written in one standard form:

\[
\text{minimize } f_0(\boldsymbol x)\quad\text{subject to}\quad f_i(\boldsymbol x)\le 0,\ i=1,\dots,m,\qquad h_i(\boldsymbol x)=0,\ i=1,\dots,p,
\]

with \(\boldsymbol x\in\mathbb R^d\). Inequalities are always written as "\(\le 0\)" (a constraint \(x\ge 1\) becomes \(1-x\le0\)), as
we did for the soft-margin SVM. Here \(m\) and \(p\) count constraints, not samples. \(f_0\) does **not** have to be convex: the
Lagrangian, the dual function and the lower bound work for every problem.

*Slides: The Primal Problem*

## Lagrangian and dual function {#lagrangian}

The **Lagrangian** adds every constraint with its own multiplier to the objective:

\[
L(\boldsymbol x,\boldsymbol\lambda,\boldsymbol\nu)=f_0(\boldsymbol x)+\sum_{i=1}^m\lambda_if_i(\boldsymbol x)+\sum_{i=1}^p\nu_ih_i(\boldsymbol x).
\]

Think of the multipliers as prices: with \(\lambda_i\ge0\), a violated inequality (\(f_i>0\)) increases \(L\), a strictly
satisfied one decreases it. The **dual function** is the smallest value of the Lagrangian over *all* \(\boldsymbol x\) (feasible or
not): \(g(\boldsymbol\lambda,\boldsymbol\nu)=\inf_{\boldsymbol x}L(\boldsymbol x,\boldsymbol\lambda,\boldsymbol\nu)\). For a fixed \(\boldsymbol x\),
\(L\) is affine in \((\boldsymbol\lambda,\boldsymbol\nu)\); \(g\) is the lower envelope of these affine functions and therefore always
concave. Example of the slides: minimize \(x^2\) s.t. \(1-x\le0\), so \(L(x,\lambda)=x^2+\lambda(1-x)\). Setting
\(\partial L/\partial x=2x-\lambda=0\) gives \(x=\lambda/2\) and \(g(\lambda)=\lambda-\lambda^2/4\).

<div class="pr-demo" data-demo="13_optimization_2/lagrangian"></div>

**Try this:**

1. Move \(\lambda\) in the left plot: the minimum of the orange curve is at \(x=\lambda/2\), its height is \(g(\lambda)\). At
   \(\lambda=1\) it is 0.75, at \(\lambda=2\) it reaches \(p^*=1\) exactly at \(x^*=1\).
2. Choose a feasible \(x\ge1\) for the dual view: its line starts at \(f_0(x)=x^2\) and never rises, so all of \(g\) lies below
   \(f_0(x)\). An infeasible \(x\) (e.g. 0) gives a rising line -- no bound.

*Slides: The Lagrangian, Lagrange Dual Function, Lagrange Dual Function (cont.)*

## Weak duality: a lower bound for every problem {#weak-duality}

**Lemma:** for every \(\boldsymbol\lambda\succeq0\) and every \(\boldsymbol\nu\), \(g(\boldsymbol\lambda,\boldsymbol\nu)\le p^*\). The proof is two
lines. At a feasible point \(\tilde{\boldsymbol x}\), every \(\lambda_if_i(\tilde{\boldsymbol x})\) is (non-negative)·(non-positive)
\(\le0\), and every \(\nu_ih_i(\tilde{\boldsymbol x})=0\); hence \(L(\tilde{\boldsymbol x},\boldsymbol\lambda,\boldsymbol\nu)\le f_0(\tilde{\boldsymbol x})\).
The infimum over all \(\boldsymbol x\) is at most this value, so \(g\le f_0(\tilde{\boldsymbol x})\) for every feasible
\(\tilde{\boldsymbol x}\), and therefore \(g\le p^*\). No convexity is needed -- but \(\lambda\ge0\) is.

<div class="pr-demo" data-demo="13_optimization_2/weak-duality"></div>

**Try this:**

1. Move \(\lambda\): between the vertical lines (the feasible set) the black curve always stays below the blue \(f_0\), outside
   it lies above. Its minimum (orange dot) is never higher than \(p^*\).
2. Look at the right plot: \(g\) is concave and made of almost straight pieces, although neither \(f_0\) nor \(f_1\) is convex.
   Its maximum \(d^*\) stays clearly below \(p^*\): a positive duality gap.

*Slides: Optimal Value and Lower Bound (lemma, illustration, dual function and the two proof slides)*

## The dual problem and the duality gap {#dual-problem}

Every \(g(\boldsymbol\lambda,\boldsymbol\nu)\) with \(\boldsymbol\lambda\succeq0\) is a lower bound, so we look for the best one:

\[
\text{maximize } g(\boldsymbol\lambda,\boldsymbol\nu)\quad\text{subject to}\quad\boldsymbol\lambda\succeq 0 .
\]

This **Lagrange dual problem** is always convex (a concave function is maximized over a convex set), even if the primal is
not. Its optimal value \(d^*\) satisfies \(d^*\le p^*\) (weak duality); \(p^*-d^*\) is the optimal **duality gap**. If it is zero,
\(p^*=d^*\), we have **strong duality**, and solving the dual gives the primal optimal value. In the example of the
[Lagrangian demo](#lagrangian) the best bound is \(d^*=g(2)=1=p^*\), and the minimizer of \(L(\cdot,\lambda^*)\) is the primal
optimum \(x^*=1\). In the [non-convex example](#weak-duality), \(d^*<p^*\).

*Slides: The Lagrange Dual Problem, The Lagrange Dual Problem (cont.) (two slides)*

## Slater's condition: when is the gap zero? {#slater}

**Slater's condition:** if the problem is convex (\(f_0,\dots,f_m\) convex, equality constraints affine
\(\mathbf A\boldsymbol x=\boldsymbol b\)) and there is one **strictly feasible** point -- \(f_i(\boldsymbol x)<0\) for all \(i\), a point with
some room to every wall -- then strong duality holds. It is sufficient, not necessary, and it does not say that the optimum
itself is strictly feasible. **Refinement:** affine inequality constraints need not hold strictly; if all constraints are
affine, plain feasibility is enough. Without room, even a convex problem can have a gap: minimize \(e^{-x}\) s.t.
\(x^2/y\le0\) (\(y>0\)) forces \(x=0\), so \(p^*=1\), but along \(y=x^3\) the Lagrangian \(e^{-x}+\lambda/x\) creeps down to 0, so
\(d^*=0\) (Boyd and Vandenberghe, Exercise 5.21).

<div class="pr-demo" data-demo="13_optimization_2/slater"></div>

**Try this:**

1. Curved wall: lower the room \(r\) to 0. The maximizer \(\lambda^*=1/(2\sqrt r)\) runs away to infinity; at \(r=0\) the bound
   \(d^*=0\) is approached but never attained, and KKT has no multiplier.
2. Flat walls: the same feasible set \(\{0\}\) at \(r=0\), but written with two affine constraints the optimal multipliers
   \(\lambda_1=0,\lambda_2=1\) exist and \(d^*=p^*\). This is why the SVM, whose constraints are affine in
   \((\boldsymbol\alpha,\alpha_0)\), always has strong duality when it is feasible.

*Slides: Slater's Condition, Refinement of Slater's Condition, Geek Break "When Slater fails (1/3) What the condition asks for", Geek Break "When Slater fails (2/3) A convex problem with a gap", Geek Break "When Slater fails (3/3) Flat walls are safe"*

## The KKT conditions {#kkt}

If strong duality holds and \(\boldsymbol x^*\), \((\boldsymbol\lambda^*,\boldsymbol\nu^*)\) are optimal, then
\(f_0(\boldsymbol x^*)=g(\boldsymbol\lambda^*,\boldsymbol\nu^*)\le L(\boldsymbol x^*,\boldsymbol\lambda^*,\boldsymbol\nu^*)\le f_0(\boldsymbol x^*)\): the chain
starts and ends with the same value, so both inequalities are equalities. Hence \(\boldsymbol x^*\) minimizes the Lagrangian, and
every term \(\lambda_i^*f_i(\boldsymbol x^*)\) is zero. These are the **Karush-Kuhn-Tucker conditions**:

1. primal feasibility: \(f_i(\boldsymbol x^*)\le0\), \(h_i(\boldsymbol x^*)=0\);
2. dual feasibility: \(\boldsymbol\lambda^*\succeq0\);
3. complementary slackness: \(\lambda_i^*f_i(\boldsymbol x^*)=0\) for all \(i\);
4. stationarity: \(\nabla f_0(\boldsymbol x^*)+\sum_i\lambda_i^*\nabla f_i(\boldsymbol x^*)+\sum_i\nu_i^*\nabla h_i(\boldsymbol x^*)=\boldsymbol 0\).

Geometrically, \(-\nabla f_0(\boldsymbol x^*)\) is a non-negative combination of the gradients of the **active** constraints. KKT is
necessary under strong duality, sufficient for convex problems, and both for convex problems with Slater's condition --
so the SVM can be solved entirely through its KKT conditions. (Karush 1939, Kuhn and Tucker 1951.)

<div class="pr-demo" data-demo="13_optimization_2/kkt"></div>

**Try this:**

1. *c = (2, 1.5)*: \(\boldsymbol x^*=(0.75,0.25)^T\) on the hypotenuse, \(-\nabla f_0=(2.5,2.5)^T=2.5\,\nabla f_1\): \(\lambda_1^*=2.5\),
   the other two constraints are inactive with \(\lambda^*=0\).
2. *c = (2, -0.5)*: the optimum is the vertex \((1,0)^T\), \(\lambda_1^*=2\), \(\lambda_3^*=3\); \(-\nabla f_0\) lies in the green cone.
3. Drag \(c\) into the triangle: no constraint is active, all \(\lambda_i^*=0\), and \(\nabla f_0(\boldsymbol x^*)=\boldsymbol 0\).

*Slides: Karush-Kuhn-Tucker Optimality Conditions (stationarity, the four conditions, the geometric picture, the proof of complementary slackness, necessary and sufficient)*

## Active vs. idle constraints, and the price of a wall {#active-idle}

Complementary slackness says: a constraint either **pushes** (active, \(f_i(\boldsymbol x^*)=0\), typically \(\lambda_i^*>0\)) or is **idle**
(\(f_i(\boldsymbol x^*)<0\), \(\lambda_i^*=0\)). With \(f_0=x^2\) and the wall \(x\ge1\) the optimum sits on the wall, \(x^*=1\), and
stationarity \(2x^*-\lambda^*=0\) gives \(\lambda^*=2\). With \(f_0=(x-2)^2\) the unconstrained minimum is feasible and \(\lambda^*=0\).
The value of \(\lambda^*\) has a meaning: loosen the wall to \(f_1(\boldsymbol x)\le u\); then \(p^*(u)\ge p^*(0)-\lambda^*u\), with
equality to first order, so

\[
\frac{\mathrm dp^*}{\mathrm du}\Big|_{u=0}=-\lambda^* .
\]

\(\lambda_i^*\) is the **shadow price** of constraint \(i\): how much the optimum improves per unit of extra room. In the SVM each
sample gives one constraint; samples with \(\lambda_i^*=0\) are idle walls and do not influence the solution -- only the support
vectors do.

<div class="pr-demo" data-demo="13_optimization_2/active-idle"></div>

**Try this:**

1. Default \(a=0\), \(b=1\): \(\lambda^*=2\), and in the right plot \(p^*(u)=(1-u)^2\) touches the dashed tangent \(1-2u\).
2. Move the minimum to \(a=2\): the wall becomes idle, \(\lambda^*=0\), and \(p^*(u)\) is flat around \(u=0\).
3. Move the wall \(b\) and watch \(\lambda^*=2(b-a)\) grow the deeper the wall cuts into the parabola.

*Slides: Active vs. Idle Constraints, Geek Break "Worth of a multiplier (1/3) Move the wall", Geek Break "Worth of a multiplier (2/3) The slope is −λ\*", Geek Break "Worth of a multiplier (3/3) Which wall costs most?"*

## Check your understanding

??? question "Why is the dual function always concave, even for a non-convex problem?"
    For each fixed \(\boldsymbol x\), \(L(\boldsymbol x,\boldsymbol\lambda,\boldsymbol\nu)\) is an affine function of the multipliers. \(g\) is the
    pointwise infimum of this family of affine functions, and such an infimum is always concave.

??? question "Where in the proof of weak duality do we need \(\boldsymbol\lambda\succeq 0\)?"
    In the step \(\lambda_if_i(\tilde{\boldsymbol x})\le0\) at a feasible point: \(f_i(\tilde{\boldsymbol x})\le0\), so the product is
    non-positive only if \(\lambda_i\ge0\).

??? question "Compute the dual function of minimize \(x^2\) s.t. \(1-x\le0\) and check the KKT conditions at \(x^*=1\), \(\lambda^*=2\)."
    \(L=x^2+\lambda(1-x)\), minimized at \(x=\lambda/2\): \(g(\lambda)=\lambda-\lambda^2/4\), maximal at \(\lambda^*=2\) with
    \(d^*=1=p^*\). KKT: \(1-x^*=0\le0\), \(\lambda^*=2\ge0\), \(\lambda^*(1-x^*)=0\), \(2x^*-\lambda^*=0\). All hold.

??? question "What does Slater's condition require, and why does the SVM not need a strictly feasible point?"
    A convex problem and one point that satisfies all inequality constraints strictly. Affine constraints need only be
    satisfied (refined Slater); the SVM constraints are affine in \((\boldsymbol\alpha,\alpha_0,\boldsymbol\xi)\), so feasibility suffices.

??? question "What does \(\lambda_i^*=0\) tell you about constraint \(i\)?"
    The constraint does not influence the optimum (to first order): loosening or tightening it a little does not change
    \(p^*\). For an SVM this means that the corresponding sample is not a support vector.
