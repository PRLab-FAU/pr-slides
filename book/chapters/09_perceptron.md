# 09 · Rosenblatt's Perceptron

<div class="slide-links" markdown>
[Slides (PDF)](../slides/09_perceptron.pdf){ .btn } [Slides (PowerPoint)](../slides/09_perceptron.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - The perceptron is a linear classifier \(y^* = \operatorname{sgn}(\boldsymbol\alpha^T\boldsymbol x + \alpha_0)\) with classes \(y=\pm 1\).
    - Its learning rule is one line: *add every misclassified sample to the weights*.
    - The result depends on the start and on the order of the samples; it only converges if the classes are linearly separable.
    - The number of updates is bounded by \((1+M^2)/\rho^2\) -- the geometry (radius \(M\), margin \(\rho\)), not the dimension.

## The objective: distances of the mistakes {#objective-function}

Let \(\mathcal M\) be the set of misclassified samples, i.e. those with \(y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\le 0\).
The perceptron minimizes

\[
D(\alpha_0,\boldsymbol\alpha) = -\sum_{\boldsymbol x_i\in\mathcal M} y_i\,(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0).
\]

Every summand is positive and proportional to the distance of \(\boldsymbol x_i\) from the boundary. So \(D\) is **not** the
number of mistakes: one sample far on the wrong side costs more than several samples just across the line. Written with the
*perceptron loss* \(\max(0,-z)\) of \(z = y(\boldsymbol\alpha^T\boldsymbol x+\alpha_0)\), the sum runs over all samples.

<div class="pr-demo" data-demo="09_perceptron/losses"></div>

**Try this:** put \(z\) between 0 and 1. The sample is classified correctly, so the perceptron is satisfied -- only the hinge
loss of the support vector machine still asks for a larger margin.

*Slides: Objective Function, Objective Function (cont.)*

## One update: add the mistake {#one-update}

The gradient of a single summand gives the update rule (learning rate 1, which loses nothing when we start at zero):

\[
\begin{pmatrix}\alpha_0\\ \boldsymbol\alpha\end{pmatrix} \leftarrow
\begin{pmatrix}\alpha_0\\ \boldsymbol\alpha\end{pmatrix} + \begin{pmatrix} y_i\\ y_i\boldsymbol x_i\end{pmatrix}.
\]

For the offending sample the score \(y_i\boldsymbol x_i^T\boldsymbol\alpha\) grows by \(\|\boldsymbol x_i\|^2\): the boundary
rotates towards classifying it correctly -- but one update is not always enough.

<div class="pr-demo" data-demo="09_perceptron/update"></div>

**Try this:** drag \(\boldsymbol x_i\) close to the origin. The gain \(\|\boldsymbol x_i\|^2\) becomes small and the sample often
stays misclassified after the update.

*Slides: Minimization of Objective Function, What Does One Update Do?*

## Perceptron learning at work {#perceptron-learning}

The algorithm visits the samples in a fixed order and updates on every mistake until a full pass is free of mistakes. The
final weights are the sum of all samples that ever caused an update -- the history of the training run.

<div class="pr-demo" data-demo="09_perceptron/learning"></div>

**Try this:**

1. Press *Step* repeatedly on the slide data set and compare with the table on the slide *Perceptron Learning at Work*.
2. Press *Shuffle visiting order* and run again: the final line is different -- the solution is not unique.
3. Add an orange square deep inside the blue class (choose *y = -1* and click). The data are no longer linearly separable and
   the algorithm never stops.

*Slides: Perceptron Learning at Work, Remarks on Perceptron Learning*

## Convergence: margin, not dimension {#convergence}

If a separating hyperplane with unit normal keeps every sample at least \(\rho\) away and all samples lie in a ball of radius
\(M\), the number of updates is at most \((\alpha_0^{*2}+1)(1+M^2)/\rho^2\) (Rosenblatt, Novikoff). The proof only uses inner
products and the Cauchy--Schwarz inequality, so the dimension \(d\) never appears.

<div class="pr-demo" data-demo="09_perceptron/margin"></div>

**Try this:** run the experiment for \(d=2\) and \(d=200\). The counts stay below the bound in both cases, and halving
\(\rho\) roughly quadruples the bound.

*Slides: Convergence of Learning Algorithm, Geek Break "No d in the bound"*

## Check your understanding

??? question "Why is \(D\) not the number of misclassified samples?"
    Each misclassified sample contributes \(-y_i(\boldsymbol\alpha^T\boldsymbol x_i+\alpha_0)\), which grows with its distance
    from the boundary. A count would be piecewise constant and give no useful gradient.

??? question "Why does the result depend on the order of the samples?"
    The final weights are the sum of the samples that triggered updates. A different order produces different mistakes on the
    way, hence a different sum -- every hyperplane that separates the data is an acceptable end point.

??? question "What happens if the classes are not linearly separable?"
    There is always a misclassified sample, so there is always another update; the weights cycle and the algorithm does not
    converge. Logistic regression and the soft-margin SVM handle this case.

??? question "Which quantities control the number of updates?"
    The radius \(M\) of the data and the margin \(\rho\) of the best separating hyperplane (and its offset \(\alpha_0^*\)) --
    not the number of samples and not the dimension.
