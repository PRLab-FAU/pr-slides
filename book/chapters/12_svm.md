# 12 · Support Vector Machines I

<div class="slide-links" markdown>
[Slides (PDF)](../slides/12_svm.pdf){ .btn } [Slides (PowerPoint)](../slides/12_svm.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - For separable data there are infinitely many separating lines; the support vector machine (SVM) picks the one with the
      **widest margin** -- a unique solution.
    - The signed distance of \(\boldsymbol x\) to the hyperplane \(f(\boldsymbol x)=\boldsymbol\alpha^T\boldsymbol x+\alpha_0=0\) is
      \(f(\boldsymbol x)/\|\boldsymbol\alpha\|_2\); the lines \(f=\pm 1\) are \(2/\|\boldsymbol\alpha\|_2\) apart.
    - Hard margin: minimize \(\frac12\|\boldsymbol\alpha\|_2^2\) subject to \(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\ge 1\) --
      a convex quadratic program.
    - Soft margin: slack variables \(\xi_i\ge 0\) with cost \(\mu\sum_i\xi_i\); equivalently hinge loss plus an L2 regularizer.
    - A wide margin limits the capacity (VC dimension) of the classifier, independent of the dimension.

## Motivation: which separating line? {#motivation}

Assume two classes with labels \(y_i\in\{-1,+1\}\) that a straight line can separate. Then there are infinitely many such
lines: all have zero training error, but some pass very close to the samples. The perceptron stops at *some* separating
line, depending on its start and on the order of the samples. Boser, Guyon and Vapnik (1992) proposed a clear criterion
instead: separate the classes **and** maximize the distance to the closest sample of either class. This gives a unique
hyperplane and, in most cases, better generalization. If the classes are not separable, we will allow a few violations
(soft margin).

<div class="pr-demo" data-demo="12_svm/separating"></div>

**Try this:**

1. Press *Perceptron run* a few times: every gray line separates the data, but each run gives another one.
2. Compare the closest-sample distance of the perceptron lines with the maximum margin in the bar chart -- the SVM bar is
   always the highest: the SVM line keeps the largest possible distance.
3. Drag an orange dot below the blue squares: no separating line exists any more, the perceptron never stops and the hard
   margin has no solution.

*Slides: Motivation, Motivation (cont.)*

## Hyperplanes, normal vectors and distances {#linear-algebra}

The decision boundary is the zero set of the affine function \(f(\boldsymbol x)=\boldsymbol\alpha^T\boldsymbol x+\alpha_0\). For
two points on the hyperplane, \(\boldsymbol\alpha^T(\boldsymbol x_1-\boldsymbol x_2)=0\): \(\boldsymbol\alpha\) is orthogonal to the
hyperplane, and \(\boldsymbol n=\boldsymbol\alpha/\|\boldsymbol\alpha\|_2\) is its unit normal. The **signed distance** of a point is

\[
d=\frac{f(\boldsymbol x)}{\|\boldsymbol\alpha\|_2},
\]

positive on the side \(\boldsymbol\alpha\) points to. A point on \(f=+1\) and a point on \(f=-1\) satisfy
\(\boldsymbol\alpha^T(\boldsymbol x_1-\boldsymbol x_2)=2\), so the two lines are \(2/\|\boldsymbol\alpha\|_2\) apart -- this will
be the margin. Slide example: \(\boldsymbol\alpha=(1,1)^T\), \(\alpha_0=-2\), \(\boldsymbol x=(3,2)^T\) gives \(d=3/\sqrt2\approx
2.12\), the foot point \((1.5,0.5)^T\), and lines \(f=\pm1\) that are \(\sqrt2\) apart.

<div class="pr-demo" data-demo="12_svm/distance"></div>

**Try this:**

1. Drag \(\boldsymbol x\) across the line: the sign of \(d\) flips, and the dashed segment always meets the line at a right
   angle.
2. Move the scale \(s\): \((s\boldsymbol\alpha, s\alpha_0)\) describes the *same* line, but the lines \(f=\pm1\) move closer
   together for \(s>1\). Distances do not change with \(s\), only the values of \(f\).

*Slides: Remarks on Linear Algebra (three slides)*

## The hard-margin problem {#hard-margin}

We demand that every sample is on its correct side with a safety distance: \(f(\boldsymbol x_i)\le -1\) for \(y_i=-1\) and
\(f(\boldsymbol x_i)\ge +1\) for \(y_i=+1\), in one line \(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\ge 1\). Then no sample lies
inside the street between \(f=-1\) and \(f=+1\), whose width is \(2/\|\boldsymbol\alpha\|_2\). Maximizing the width is the same as

\[
\min_{\boldsymbol\alpha,\alpha_0}\ \frac12\|\boldsymbol\alpha\|_2^2\quad\text{subject to}\quad
y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)-1\ge 0\quad\forall i .
\]

For separable data the maximum margin equals the distance of the two **convex hulls**, and the boundary is the
perpendicular bisector of their shortest connection. The samples on the margin lines are the **support vectors**; all
other samples could be removed without changing the solution. Toy data of the slides: \(\boldsymbol\alpha=(0,1)^T\),
\(\alpha_0=-2\), margin 2, support vectors \((1,1)^T\), \((3,1)^T\), \((2,3)^T\).

<div class="pr-demo" data-demo="12_svm/hard-margin"></div>

**Try this:**

1. Press *Remove non-support vectors*: the street stays exactly where it was.
2. Drag a support vector, e.g. \((2,3)^T\), down: the street gets narrower and tilts. Drag a non-support vector around
   (outside the street): nothing changes.
3. Switch on *disks of radius M/2*: the disks of the support vectors touch the boundary but never cross it.

*Slides: Constrained Optimization Problem, Constrained Optimization Problem (cont.), Maximum Margin and Convex Hulls*

## Why "≥ 1" and why the squared norm? {#canonical-hyperplane}

The "1" in the constraint is not an assumption about the data. \((s\boldsymbol\alpha, s\alpha_0)\) with \(s>0\) gives the same
classifier, so one parameter is redundant; we fix the scale such that the closest samples have \(y_if(\boldsymbol x_i)=1\)
(the **canonical hyperplane**). In the demo of the [distance section](#linear-algebra) the scale slider shows this freedom.
With this scale, maximizing \(2/\|\boldsymbol\alpha\|_2\), minimizing \(\|\boldsymbol\alpha\|_2\) and minimizing
\(\frac12\|\boldsymbol\alpha\|_2^2\) all give the same \(\boldsymbol\alpha\) (monotone transforms). The last one is a smooth
quadratic with gradient \(\boldsymbol\alpha\). In 1-D with samples \(x=\pm1\) the constraint becomes \(\alpha\ge 1\), and all
three criteria choose \(\alpha=1\), a street of width 2.

*Slides: Constrained Optimization Problem (cont.), Geek Break "Why ≥ 1? (1/2) The scale is free", Geek Break "Why ≥ 1? (2/2) From the margin to the squared norm"*

## A convex problem with a unique solution {#convex-problem}

The hard-margin SVM has a convex quadratic objective and linear constraints: a **quadratic program**. Interior point methods
or special SVM solvers find its solution reliably; standard libraries can be used. Because \(\frac12\|\boldsymbol\alpha\|_2^2\)
is strictly convex, the optimal \(\boldsymbol\alpha\) is unique. The dual problem and the support vectors via the KKT
conditions follow in [Support Vector Machines II](14_svm_2.md), after the duality chapter.

*Slides: Constrained Optimization Problem (cont.)*

## Wide streets: robustness and capacity {#wide-streets}

Why should a wide street help on new data? Every training sample is at least \(M/2\) away from the boundary
(\(M=2/\|\boldsymbol\alpha\|_2\)), so a new sample that is a training sample plus noise shorter than \(M/2\) gets the same label.
A second argument counts patterns: the **VC dimension** \(h\) is the largest number of points that a family of classifiers
can label in all \(2^h\) ways (it *shatters* them). Lines in \(\mathbb R^2\) shatter 3 points in general position but no 4
points (XOR), so \(h=3\); hyperplanes in \(\mathbb R^d\) have \(h=d+1\). Vapnik's bound says test error \(\le\) training error
+ a term growing with \(h/m\). For lines with a street of width \(M\) on data inside a ball of diameter \(D\),

\[
h\le\min\left\{\frac{D^2}{M^2},\,d\right\}+1,
\]

independent of \(d\) once the street is wide: maximizing the margin is capacity control.

<div class="pr-demo" data-demo="12_svm/vc"></div>

**Try this:**

1. With 3 points all 8 labelings are separable. Choose *4 points (XOR)*: two labelings fail. Drag one of the 4 points
   into the triangle of the others -- still not all 16 labelings work.
2. Choose *3 collinear points*: the labeling "+ - +" fails, yet the VC dimension of lines is still 3 (it needs only *one*
   set of 3 points that is shattered).
3. Set \(d=1000\) and \(M/D=0.2\): the bound is \(h\le 26\) instead of 1001.

*Slides: Geek Break "Wide streets (1/3) Robust to small shifts", Geek Break "Wide streets (2/3) Capacity: the VC dimension", Geek Break "Wide streets (3/3) The margin limits the capacity"*

## The soft margin: slack variables {#soft-margin}

If the classes are not linearly separable, the hard-margin constraints cannot all hold. We give every sample a **slack
variable** \(\xi_i\ge0\) that allows it to come closer than the margin line, and pay \(\mu\xi_i\) for it:

\[
\min\ \frac12\|\boldsymbol\alpha\|_2^2+\mu\sum_i\xi_i\quad\text{s.t.}\quad
-(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)-1+\xi_i)\le 0,\quad -\xi_i\le 0 .
\]

At the optimum \(\xi_i=\max(0,1-y_if(\boldsymbol x_i))\): \(\xi_i=0\) on or outside the own margin line, \(0<\xi_i<1\) inside the
street but correct, \(\xi_i>1\) misclassified. Hence \(\sum_i\xi_i\) bounds the number of training errors. \(\xi_i\) is measured
in units of \(f\); the geometric distance to the own margin line is \(\xi_i/\|\boldsymbol\alpha\|_2\). The weight \(\mu>0\) (often
called \(C\)) trades street width against violations. Toy data with \(\mu=1\): \(\boldsymbol\alpha=\frac1{13}(2,10)^T\),
\(\alpha_0=-\frac{29}{13}\), slacks 1.08, 0.54, 0.62, 1.77.

<div class="pr-demo" data-demo="12_svm/soft-margin"></div>

**Try this:**

1. Compare the slack bars at \(\mu=1\) with the slide: the four slacks sum to 4.0, an upper bound on the 2 training errors.
2. Increase \(\mu\) to 100: violations get expensive, the street becomes narrow. Decrease it to 0.03: a very wide street
   with many violations.
3. Drag the misclassified orange dot at \((1.5,1.6)^T\) up into the orange class: the problem becomes almost separable and the slacks
   shrink.

*Slides: Non-linearly Separable Classes, Non-linearly Separable Classes (cont.)*

## Hinge loss plus regularizer {#hinge-loss}

For fixed \((\boldsymbol\alpha,\alpha_0)\), write \(z_i=y_if(\boldsymbol x_i)\). The slack \(\xi_i\) appears only in \(\mu\xi_i\)
(to be small) and in \(\xi_i\ge0\), \(\xi_i\ge1-z_i\). So its best value is the larger lower limit, the **hinge loss**
\(\max(0,1-z_i)\). Substituting gives an unconstrained convex problem (with a kink at \(z_i=1\)):

\[
\min_{\boldsymbol\alpha,\alpha_0}\ \frac12\|\boldsymbol\alpha\|_2^2+\mu\sum_{i=1}^m\max\bigl(0,\,1-y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\bigr).
\]

Divided by \(\mu\): hinge loss \(+\frac\lambda2\|\boldsymbol\alpha\|_2^2\) with \(\lambda=1/\mu\) -- the recipe of ridge regression
and logistic regression with another loss. \(\mu\to\infty\) forbids slack and gives the hard margin (if the data are
separable).

<div class="pr-demo" data-demo="12_svm/hinge"></div>

**Try this:**

1. Every dot in the left plot lies on the hinge: the samples with \(z_i\ge1\) at \(\xi=0\), the violators on the slope.
2. Move \(\mu\) from small to large and watch the right plot: the street width falls from about 11.5 to 1.37, the total
   slack levels off at about 3.8 -- it can never reach 0 because the toy data are not separable.

*Slides: Geek Break "Where did the constraints go? (1/2) Optimal slack", Geek Break "Where did the constraints go? (2/2) Loss plus regularizer"*

## Check your understanding

??? question "What is the concept of an SVM?"
    Among all hyperplanes that separate the training data, choose the one with the largest distance to the closest samples
    of both classes (maximum margin). This gives a unique solution, and a wide margin limits the capacity of the classifier.

??? question "Why is the margin \(2/\|\boldsymbol\alpha\|_2\)?"
    A point on \(f=+1\) and a point on \(f=-1\) satisfy \(\boldsymbol\alpha^T(\boldsymbol x_1-\boldsymbol x_2)=2\). The distance between
    the two parallel lines is the component of \(\boldsymbol x_1-\boldsymbol x_2\) along the unit normal
    \(\boldsymbol\alpha/\|\boldsymbol\alpha\|_2\), which is \(2/\|\boldsymbol\alpha\|_2\).

??? question "Write down the hard-margin and the soft-margin optimization problems."
    Hard: minimize \(\frac12\|\boldsymbol\alpha\|_2^2\) s.t. \(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\ge1\) for all \(i\).
    Soft: minimize \(\frac12\|\boldsymbol\alpha\|_2^2+\mu\sum_i\xi_i\) s.t. \(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\ge1-\xi_i\) and
    \(\xi_i\ge0\). Both are convex quadratic programs.

??? question "What does a slack value \(\xi_i=0.5\) mean? And \(\xi_i=1.5\)?"
    \(\xi_i=0.5\): the sample is inside the street but still on the correct side. \(\xi_i=1.5\): it is on the wrong side of
    the boundary (misclassified).

??? question "Which samples determine the hard-margin solution?"
    Only the support vectors, the samples on the margin lines \(y_if(\boldsymbol x_i)=1\). Removing any other sample does not
    change the solution.

??? question "What happens for \(\mu\to\infty\) and for small \(\mu\)?"
    \(\mu\to\infty\) makes every slack infinitely expensive: the hard margin (if the data are separable). A small \(\mu\) allows
    many violations in exchange for a wide street.
