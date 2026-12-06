# 16 · Laplacian Support Vector Machines

<div class="slide-links" markdown>
[Slides (PDF)](../slides/16_lapsvm.pdf){ .btn } [Slides (PowerPoint)](../slides/16_lapsvm.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Semi-supervised learning: few labeled samples, many unlabeled ones. Unlabeled data show where the boundary should *not* go.
    - A graph over all samples gives the Laplacian \(\mathbf L = \mathbf D - \mathbf W\) and the **intrinsic norm**
      \(\|f\|_I^2 = \boldsymbol f^T\mathbf L\boldsymbol f = \sum_{i<j}w_{ij}(f_i - f_j)^2\): cheap if \(f\) changes only across weak edges.
    - The **ambient norm** \(\|f\|_A^2 = \boldsymbol\beta^T\mathbf K\boldsymbol\beta\) is the norm in the reproducing kernel Hilbert space of the kernel.
    - Representer theorem: the optimal \(f\) is a kernel expansion over all \(m\) samples, labeled *and* unlabeled.
    - The LapSVM dual has the standard SVM form with a modified matrix \(\mathbf Q\); with \(\gamma_I = 0\) it is the ordinary SVM.

## Motivation: when labels are scarce {#motivation}

In the "clock" data set many unlabeled samples form a ring (the face) and two hands starting at the centre, but only one sample
per class is labeled. A supervised maximum margin classifier sees just these two points and draws a straight line between
them that cuts through the ring and a hand. A semi-supervised classifier with the intrinsic norm follows the structure of the
data. The assumption behind it: samples that are connected through dense regions share a label.

<div class="pr-demo" data-demo="16_lapsvm/lapsvm"></div>

**Try this:**

1. Compare the two panels on the clock data: the supervised SVM cuts the ring, the Laplacian SVM labels the whole ring orange
   and the centre with both hands blue.
2. Lower \(\gamma_I\) step by step: below some value the Laplacian SVM falls back to the supervised solution.
3. Switch to *two moons* (supervised 68 of 100 correct, Laplacian SVM 92). Raise \(k\) to 15: the graph gets edges between the
   moons and the agreement drops -- the graph must follow the manifold. Click more samples to label them and watch both panels.

*Slides: Motivation*

## Labeled and unlabeled data, the graph Laplacian {#graph-laplacian}

The training set \(\mathcal S = \mathcal L\cup\mathcal U\) consists of \(l\) labeled samples \((\boldsymbol x_i, y_i)\), \(i = 1,\dots,l\), and
\(u\) unlabeled samples \(\boldsymbol x_{l+1},\dots,\boldsymbol x_m\), \(m = l + u\). Over all \(m\) samples we build a graph with the
**adjacency matrix** \(\mathbf W\) (edge weights \(w_{ij}\), similarity of \(\boldsymbol x_i\) and \(\boldsymbol x_j\)), the diagonal **degree
matrix** \(\mathbf D\) with \(d_{ii} = \sum_jw_{ij}\), and the **graph Laplacian**

\[
\mathbf L = \mathbf D - \mathbf W .
\]

Every row of \(\mathbf L\) sums to zero. In practice \(w_{ij} = e^{-\|\boldsymbol x_i - \boldsymbol x_j\|^2/(2\sigma^2)}\), restricted to the
\(k\) nearest neighbours so that \(\mathbf W\) is sparse. The slide example has two triangles with weight-1 edges and one weak bridge
\(w_{34} = 0.1\), so the diagonal of \(\mathbf L\) is \((2, 2, 2.1, 2.1, 2, 2)\); it is the graph of the demo in
[The intrinsic norm](#intrinsic-norm). We also need the kernel matrix \(K_{ij} = k(\boldsymbol x_i,\boldsymbol x_j)\) and the vector
\(\boldsymbol f = (f(\boldsymbol x_1),\dots,f(\boldsymbol x_m))^T\) of decision values on all samples. (\(\mathbf L\) is not the Lagrangian here, and
\(\mathbf D\) is a matrix, not a dimension.)

*Slides: Labeled and Unlabeled Data, Graph Laplacian: Example*

## The regularization framework {#regularization}

We look for the function \(f\) in the function space \(\mathcal H_k\) of the kernel that minimizes a loss on the labeled samples
plus two regularizers:

\[
f^* = \operatorname*{argmin}_{f\in\mathcal H_k}\;\sum_{i=1}^l V(\boldsymbol x_i, y_i, f) + \gamma_A\|f\|_A^2 + \gamma_I\|f\|_I^2 .
\]

The loss decides the method: the squared loss \((y_i - f(\boldsymbol x_i))^2\) gives regularized least squares, the hinge loss
\(\max(0, 1 - y_if(\boldsymbol x_i))\) gives the SVM (hinge loss plus an L2 regularizer is exactly the soft-margin SVM). The **ambient
norm** \(\|f\|_A\) measures smoothness in the whole input space -- the usual SVM regularizer. The **intrinsic norm** \(\|f\|_I\)
measures smoothness only along the data manifold, estimated from all samples, labeled and unlabeled. With \(\gamma_I = 0\) we are
back at the ordinary SVM.

*Slides: Labeled and Unlabeled Data (cont.) (regularization framework, regularization terms)*

## Reproducing kernel Hilbert spaces {#rkhs}

A **Hilbert space** is a vector space, possibly infinite-dimensional, with an inner product (so lengths and angles can be
measured) that is complete. A **reproducing kernel Hilbert space** (RKHS) is a Hilbert space of *functions* defined by a kernel.
Its building blocks are bumps \(k(\boldsymbol x_i,\cdot)\), one per sample, with the rule
\(\langle k(\boldsymbol x_i,\cdot), k(\boldsymbol x_j,\cdot)\rangle = k(\boldsymbol x_i,\boldsymbol x_j)\). For \(f = \sum_i\beta_ik(\boldsymbol x_i,\cdot)\):

\[
\langle f, k(\boldsymbol x,\cdot)\rangle = \sum_i\beta_ik(\boldsymbol x_i,\boldsymbol x) = f(\boldsymbol x),
\qquad
\|f\|_A^2 = \langle f, f\rangle = \boldsymbol\beta^T\mathbf K\boldsymbol\beta .
\]

Evaluating \(f\) is an inner product with a bump -- the kernel *reproduces* \(f\) -- and \(\phi(\boldsymbol x) = k(\boldsymbol x,\cdot)\) is a
feature map of the kernel trick, a whole function per sample. The norm puts a number on smoothness. Since the values on all samples
are \(\boldsymbol f = \mathbf K\boldsymbol\beta\), the intrinsic norm is also quadratic in \(\boldsymbol\beta\):
\(\|f\|_I^2 = \boldsymbol\beta^T\mathbf K\mathbf L\mathbf K\boldsymbol\beta\).

<div class="pr-demo" data-demo="16_lapsvm/rkhsnorm"></div>

**Try this:**

1. Values \((1,1,1,1)\) give \(\|f\|_A^2 = 2.11\), values \((1,-1,1,-1)\) give \(27.8\): the same heights, 13 times the norm -- wiggles cost norm.
2. Choose \(f = k(-1,\cdot) - 0.5\,k(1.5,\cdot)\) and \(x_0 = 0\): \(0.607 - 0.162 = 0.444 = f(0)\), as on the slide.
3. Drag two samples close together with different values: the norm explodes.

*Slides: Reproducing Kernel Hilbert Spaces (RKHS), Geek Break "Reproducing kernels (1/3)-(3/3)"*

## Manifolds and graph construction {#manifolds}

A **manifold** looks flat (Euclidean) when you zoom in far enough but may be curved globally, like the surface of the earth:
any single flat map distorts something. The Swiss roll is a 2-D sheet rolled up in 3-D; manifold learning unrolls it. What matters
is the distance *along* the sheet: points on neighbouring windings are close in \(\mathbb R^d\) but far apart on the manifold. A
\(k\)-nearest-neighbour graph approximates the manifold, and shortest paths in the graph approximate the geodesic distance. A
classifier that is smooth in \(\mathbb R^d\) may still jump between windings; \(\|f\|_I\) penalizes jumps along graph edges only.

<div class="pr-demo" data-demo="16_lapsvm/knngraph"></div>

**Try this:**

1. With \(k = 2\): Euclidean distance 2.17, geodesic 13.4, as on the slide.
2. \(k = 1\) leaves the graph disconnected; from \(k = 4\) on, edges jump across the windings and the "geodesic" collapses towards
   the Euclidean distance. The graph must be dense enough to connect, sparse enough to respect the manifold.
3. Change \(\sigma\): the weights of the long edges shrink much faster than those of the short ones.

*Slides: Manifolds, Manifold Learning, Manifold Learning (cont.)*

## The intrinsic norm \(\boldsymbol f^T\mathbf L\boldsymbol f\) {#intrinsic-norm}

The intrinsic norm is the weighted sum of the squared differences of \(f\) over all edges (each edge counted once):

\[
\|f\|_I^2 = \sum_{i=1}^m\sum_{j\ge i}w_{ij}\big(f(\boldsymbol x_i) - f(\boldsymbol x_j)\big)^2 = \boldsymbol f^T\mathbf L\boldsymbol f .
\]

(Expand the square: \(\sum_{ij}w_{ij}f_i^2\) gives the degree terms \(\boldsymbol f^T\mathbf D\boldsymbol f\), the cross terms give \(-\boldsymbol f^T\mathbf W\boldsymbol f\).)
Neighbours with different values cost, strongly connected neighbours cost more. So \(\boldsymbol f^T\mathbf L\boldsymbol f\) is small if the
labeling cuts only weak edges, i.e. the boundary runs through low-density regions -- exactly what the clock example needs.

<div class="pr-demo" data-demo="16_lapsvm/laplacian"></div>

**Try this:**

1. Labeling (a) cuts only the bridge: \(0.1\cdot2^2 = 0.4\). Labeling (b) cuts the strong edges 1--3 and 2--3: \(2\cdot1\cdot2^2 = 8\),
   twenty times as expensive.
2. The eigenvalues are \(0, 0.064, 3, 3, 3, 3.14\). Set the bridge to 0: two zero eigenvalues -- one per connected clump.
3. Press *eigenvector of the 2nd smallest eigenvalue*: almost constant on each clump, its sign splits the graph (spectral clustering),
   and \(\boldsymbol f^T\mathbf L\boldsymbol f\) equals that eigenvalue.

*Slides: Labeled and Unlabeled Data (cont.) (intrinsic norm, what \(\boldsymbol f^T\mathbf L\boldsymbol f\) measures), Geek Break "Why Laplacian? (2/3)"*

## Why "Laplacian"? {#why-laplacian}

The Laplace operator of calculus is, in 1-D, the second derivative, and with step 1 that is a difference of differences,
\(f(t-1) - 2f(t) + f(t+1)\). On a path graph with unit weights \((\mathbf L\boldsymbol f)_i = 2f_i - f_{i-1} - f_{i+1}\): the negative second
difference; on any graph \((\mathbf L\boldsymbol f)_i = \sum_jw_{ij}(f_i - f_j)\) measures how much \(f_i\) sticks out from its neighbours.
The eigenvectors of \(\mathbf L\) are the graph's "Fourier modes": on a path with \(n\) nodes the cosines
\(v_k(i) = \cos(\pi k(i-\frac12)/n)\) with eigenvalues \(\lambda_k = 2 - 2\cos(\pi k/n)\). Writing \(\boldsymbol f = \sum_kc_k\boldsymbol v_k\),

\[
\boldsymbol f^T\mathbf L\boldsymbol f = \sum_k\lambda_k c_k^2 ,
\]

small only if \(\boldsymbol f\) consists of slow modes: penalizing \(\boldsymbol f^T\mathbf L\boldsymbol f\) prefers functions that vary slowly along the data.

<div class="pr-demo" data-demo="16_lapsvm/pathmodes"></div>

**Try this:** for the slide example \(\boldsymbol f = (0,1,2,3,2,1)\), \(\mathbf L\boldsymbol f = (-1,0,0,2,0,-1)\): zero where \(f\) is a straight line,
large at the kink. Set \(\boldsymbol f = \boldsymbol v_k\) for \(k = 0, 1, 2, \dots\): only one coefficient survives, and \(\boldsymbol f^T\mathbf L\boldsymbol f\) grows with \(k\).

*Slides: Geek Break "Why Laplacian? (1/3) and (3/3)"*

## The representer theorem {#representer}

Although \(f^*\) is searched among all functions of the RKHS, it has the form (Kimeldorf and Wahba, 1970)

\[
f^*(\boldsymbol x) = \sum_{i=1}^m\beta_i^*\,k(\boldsymbol x_i,\boldsymbol x) + \beta_0^* ,
\]

with one coefficient per sample -- all \(m\) of them, labeled and unlabeled, because the intrinsic norm involves all samples.
Why: split \(f = f_\parallel + f_\perp\) into a part in the span of the sample bumps and a part orthogonal to all of them. By the
reproducing property \(f_\perp(\boldsymbol x_i) = \langle f_\perp, k(\boldsymbol x_i,\cdot)\rangle = 0\), so the loss and \(\|f\|_I\), which only see
the values on the samples, cannot see \(f_\perp\). But by Pythagoras \(\|f\|_A^2 = \|f_\parallel\|_A^2 + \|f_\perp\|_A^2\): any
\(f_\perp\neq0\) only makes the objective worse. An infinite-dimensional search collapses to \(m\) coefficients.

<div class="pr-demo" data-demo="16_lapsvm/representer"></div>

**Try this:** at \(z = 1\), \(t = 1\) the norms are \(1.95 + 0.35 = 2.29\) (slide). Change \(t\): the values at the samples (black dots)
never move, only the norm grows with \(t^2\). Move \(z\) far away: \(f_\perp\) becomes almost the whole bump \(k(z,\cdot)\).

*Slides: Labeled and Unlabeled Data (cont.) (Representer Theorem), Geek Break "Representer theorem (1/2), (2/2)"*

## The Laplacian SVM {#lapsvm}

Insert the representer form \(\boldsymbol f = \mathbf K\boldsymbol\beta + \beta_0\boldsymbol 1\) and write the hinge loss with slack variables. The
primal problem is a quadratic program:

\[
\min_{\boldsymbol\beta\in\mathbb R^m,\,\boldsymbol\xi\in\mathbb R^l}\;\sum_{i=1}^l\xi_i + \gamma_A\boldsymbol\beta^T\mathbf K\boldsymbol\beta
+ \gamma_I\boldsymbol\beta^T\mathbf K\mathbf L\mathbf K\boldsymbol\beta
\quad\text{s.t. } y_i\Big(\sum_{j=1}^m\beta_jk(\boldsymbol x_j,\boldsymbol x_i) + \beta_0\Big)\ge 1-\xi_i,\ \xi_i\ge0,\ i = 1,\dots,l .
\]

The derivation follows the SVM dual exactly: Lagrangian with multipliers \(\lambda_i\) (margin) and \(\nu_i\) (slack);
\(\partial/\partial\beta_0\) gives \(\sum_i\lambda_iy_i = 0\), \(\partial/\partial\xi_i\) gives \(0\le\lambda_i\le1\); \(\partial/\partial\boldsymbol\beta\) gives

\[
\boldsymbol\beta = (2\gamma_A\mathbf I + 2\gamma_I\mathbf L\mathbf K)^{-1}\mathbf J_{\mathcal L}^T\mathbf Y\boldsymbol\lambda ,
\]

with \(\mathbf J_{\mathcal L} = [\mathbf I\ \mathbf 0]\in\mathbb R^{l\times m}\) (picks the labeled samples) and \(\mathbf Y = \operatorname{diag}(y_i)\).
Substituting back yields the standard SVM dual in the \(l\) variables \(\lambda_i\),
\(\max\ \sum_i\lambda_i - \frac12\boldsymbol\lambda^T\mathbf Q\boldsymbol\lambda\) s.t. \(0\le\lambda_i\le1\), \(\sum_i\lambda_iy_i = 0\), with

\[
\mathbf Q = \mathbf Y\mathbf J_{\mathcal L}\mathbf K(2\gamma_A\mathbf I + 2\gamma_I\mathbf L\mathbf K)^{-1}\mathbf J_{\mathcal L}^T\mathbf Y ,
\]

so any SVM solver can be used. Sanity check: with \(\gamma_I = 0\), \(\boldsymbol\beta = \frac1{2\gamma_A}\mathbf J_{\mathcal L}^T\mathbf Y\boldsymbol\lambda\) --
the coefficients of the unlabeled samples vanish -- and we get the soft-margin dual with \(c = 1/(2\gamma_A)\). The unlabeled data
enter only through \(\gamma_I\mathbf L\). (Computing \(\mathbf Q\) needs an \(m\times m\) inversion, expensive for many unlabeled samples;
Melacci and Belkin train in the primal instead.) The first demo of this chapter uses exactly these formulas.

<div class="pr-demo" data-demo="16_lapsvm/lapdual"></div>

**Try this:** move \(\gamma_I\) to the left end (\(\gamma_I = 0\)): only nodes 1 and 5 keep a coefficient \(\beta_i\), and with a small kernel
width the unlabeled nodes get \(f\approx\beta_0\). Increase \(\gamma_I\): the unlabeled nodes get coefficients and each clump takes the
label of its labeled node.

*Slides: Laplacian SVM: Roadmap, Laplacian Support Vector Machines, Laplacian Support Vector Machines (cont.)*

## Check your understanding

??? question "Why can unlabeled samples improve a classifier at all?"
    They show the density of the data. Under the assumption that samples connected through dense regions share a label, the
    boundary should run through low-density regions -- something the labeled samples alone cannot tell.

??? question "What does \(\boldsymbol f^T\mathbf L\boldsymbol f\) measure, and why is it small for a good labeling?"
    \(\sum_{i<j}w_{ij}(f_i - f_j)^2\): the change of \(f\) across the graph edges, weighted by their strength. A labeling that only cuts
    weak edges (between clusters) is cheap, one that cuts strong edges inside a cluster is expensive.

??? question "What is the difference between the ambient and the intrinsic norm?"
    The ambient norm \(\boldsymbol\beta^T\mathbf K\boldsymbol\beta\) measures smoothness in the whole input space (the usual SVM regularizer); the
    intrinsic norm \(\boldsymbol f^T\mathbf L\boldsymbol f\) measures smoothness only along the data manifold, estimated by a graph over all samples.

??? question "Why does the sum in the representer theorem run over the unlabeled samples too?"
    The intrinsic norm depends on the values of \(f\) at all \(m\) samples. Only the component of \(f\) orthogonal to *all* sample bumps
    is invisible to the objective, so \(f^*\) lies in the span of all \(m\) bumps.

??? question "What happens to the LapSVM for \(\gamma_I = 0\)?"
    \(\boldsymbol\beta = \frac1{2\gamma_A}\mathbf J_{\mathcal L}^T\mathbf Y\boldsymbol\lambda\): only labeled samples get coefficients, \(\mathbf Q\) becomes the
    labeled kernel matrix with labels, and the dual is the ordinary soft-margin SVM with \(c = 1/(2\gamma_A)\).
