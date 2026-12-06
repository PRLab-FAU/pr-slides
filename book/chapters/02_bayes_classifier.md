# 02 · Pattern Recognition Basics

<div class="slide-links" markdown>
[Slides (PDF)](../slides/02_bayes_classifier.pdf){ .btn } [Slides (PowerPoint)](../slides/02_bayes_classifier.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - Prior \(p(y)\), class conditional \(p(\boldsymbol x|y)\), joint \(p(\boldsymbol x,y)\), evidence \(p(\boldsymbol x)\) and
      posterior \(p(y|\boldsymbol x)\) answer different questions; Bayes' rule connects them.
    - The Bayesian decision rule: \(y^* = \operatorname{argmax}_y p(y|\boldsymbol x) = \operatorname{argmax}_y p(y)\,p(\boldsymbol x|y)\).
    - It is optimal for the \((0,1)\)-loss; its remaining error, the **Bayes error**, is the overlap of the classes.
    - Unequal costs move the posterior threshold away from 0.5 -- costs act like priors.
    - In practice the densities must be estimated, and the \((0,1)\)-loss cannot be optimized directly: the rest of the
      lecture is about estimating \(p(y|\boldsymbol x)\) well.

## Classification of simple patterns {#supervised}

A system for simple patterns has the structure of the Introduction: signal \(\boldsymbol f\) → preprocessing
(\(\boldsymbol g\)) → feature extraction (\(\boldsymbol c\)) → classification (\(y\)), set up by learning from training
samples. From now on the class is written \(y\) and the feature vector \(\boldsymbol x\). In **supervised learning** the
\(m\) training samples come with their class numbers,
\(S = \{(\boldsymbol x_1,y_1),\dots,(\boldsymbol x_m,y_m)\}\) with \(\boldsymbol x_i\in\mathcal X\subseteq\mathbb R^d\). In
**unsupervised learning** only \(S=\{\boldsymbol x_1,\dots,\boldsymbol x_m\}\) is given; even the number of classes may be
unknown (clustering, chapter 17).

*Slides: Classification of Simple Patterns, Classification of Simple Patterns (cont.)*

## Prior, class conditional, joint, evidence, posterior {#count-table}

The vocabulary of the whole lecture, with \(y\in\{0,1\}\) or \(y\in\{-1,+1\}\):

| term | symbol | question it answers (fruit example) |
|---|---|---|
| prior | \(p(y)\) | How common are apples at all? |
| class conditional | \(p(\boldsymbol x\mid y)\) | How often is an apple yellow? |
| joint | \(p(\boldsymbol x, y)\) | How often is a fruit a yellow apple? |
| evidence | \(p(\boldsymbol x)\) | How often is *any* fruit yellow? |
| posterior | \(p(y\mid \boldsymbol x)\) | Is it an apple, given it is yellow? |

The posterior is what every classifier is after. With a count table all terms can be read off directly: single cells
over the total give the joint, row and column sums give prior and evidence (marginalization), and **conditioning means
restricting to one row or column and dividing by its sum**. The slides use 51 flips of a red and a green coin.

<div class="pr-demo" data-demo="02_bayes_classifier/count-table"></div>

**Try this:**

1. Select *class conditional* and click the green-heads cell: \(p(\text{heads}|\text{green}) = 1/19\). Switch to
   *posterior*: \(p(\text{green}|\text{heads}) = 1/18\) -- a different question, a different denominator.
2. Compare the *posterior* in the line under the demo with the Bayes-rule check below the table: they always agree.

*Slides: Bayesian Classifier, Reading the Terms: A Fruit Example, Bayesian Classifier (cont.) (coin table)*

## Bayes' rule {#bayes-rule}

The joint density can be factorized in two ways,
\(p(\boldsymbol x,y) = p(y)\,p(\boldsymbol x|y) = p(\boldsymbol x)\,p(y|\boldsymbol x)\). Solving for the posterior and writing
the evidence as a marginal of the joint gives

\[
p(y|\boldsymbol x) = \frac{p(y)\,p(\boldsymbol x|y)}{p(\boldsymbol x)}
= \frac{p(y)\,p(\boldsymbol x|y)}{\sum_{y'} p(y')\,p(\boldsymbol x|y')} .
\]

\(y\) is discrete, so we sum over it; \(\boldsymbol x\) is continuous, so \(p(y) = \int p(\boldsymbol x,y)\,d\boldsymbol x\) is an
integral. A picture: stack the curves \(p(y)\,p(x|y)\) on top of each other. The total height is the evidence, each class's
**share of the column** is its posterior. Dividing by \(p(x)\) rescales every column to height 1 -- it never changes which
class is larger.

<div class="pr-demo" data-demo="02_bayes_classifier/stacking"></div>

**Try this:**

1. Drag the probe to \(x=0\): \(p(y{=}1|x) = 0.169/0.208 = 0.81\), as on the slide.
2. Move the probe onto the dashed line: there both posteriors are 0.5. Change the prior and watch the line move.
3. Make class 2 wide (std. dev. 2): a second boundary appears on the left, where the wide curve wins again.

*Slides: Bayesian Classifier (cont.) (Bayes rule, posterior, marginal), Bayes Rule as Stacking*

## Bayes' rule at work: coins {#coins}

On the coin table Bayes' rule reproduces the posterior read from the table:
\(p(\text{red}|\text{heads}) = \frac{\frac{32}{51}\cdot\frac{17}{32}}{\frac{18}{51}} = \frac{17}{18}\). Deciding for the
largest posterior gives heads → red and tails → green. The errors that remain are the green heads and the red tails,
\(16/51\approx 31\,\%\) -- no rule based on the outcome alone can do better on this table: it is its Bayes error. Select
*Bayes decision* in the [count-table demo](#count-table) to see it.

*Slides: Bayes Rule at Work: Coins*

## Base rates {#base-rate}

Bayes' rule turns \(p(x|y)\) into \(p(y|x)\) -- and intuition gets this badly wrong. A test finds 80 % of the ill
(sensitivity \(p(\text{pos}|\text{ill}) = 0.8\)) with a false-alarm rate of \(50/990\approx 0.05\), and 1 % of the patients are
ill. A positive test means

\[
p(\text{ill}|\text{pos}) = \frac{0.8\cdot 0.01}{0.8\cdot 0.01 + 0.0505\cdot 0.99} = \frac{0.008}{0.058} = 0.14,
\]

not 80 %. Counting people makes it obvious: of 1000 patients, 8 ill and 50 healthy test positive. This is exactly the
precision of classifier B in the Introduction: precision is a **posterior**, recall a **class conditional**. With the same
test in a specialist clinic (\(\pi = p(\text{ill}) = 50\,\%\)) a positive test means 94 %.

<div class="pr-demo" data-demo="02_bayes_classifier/base-rate"></div>

**Try this:**

1. Press *Screening* and *Specialist clinic*: same test, same ROC point, totally different meaning of "positive".
2. At 1 % prevalence, raise the sensitivity to 1.0: \(p(\text{ill}|\text{pos})\) hardly changes. Lower the false-alarm rate
   instead -- that is what helps for rare classes.

*Slides: Geek Break "Base rates (1/3) A test finds 80 % of the ill", "(2/3) Bayes rule gives the precision", "(3/3) Same test, different prior"*

## The Bayesian decision rule {#decision-rule}

Decide for the class with the largest posterior. The evidence does not depend on \(y\) and the logarithm is monotone, so

\[
y^* = \operatorname*{argmax}_y p(y|\boldsymbol x) = \operatorname*{argmax}_y p(y)\,p(\boldsymbol x|y)
= \operatorname*{argmax}_y \bigl\{\log p(y) + \log p(\boldsymbol x|y)\bigr\}.
\]

In pictures: decide for the larger curve \(p(y)\,p(x|y)\); the decision boundary lies where both posteriors are 0.5. The
prior enters as the additive term \(\log p(y)\), so a frequent class shifts the boundary towards the rarer one -- for
\(p(y{=}1)=0.7\), \(\mathcal N(x;-1,1)\) vs. \(\mathcal N(x;1.5,1)\) from 0.25 to 0.59. Where the classes overlap, errors are
unavoidable even for the optimal rule: the gray area, the **Bayes error** (9.36 % here). Any other rule assigns some \(x\) to
the smaller curve and pays the difference on top.

<div class="pr-demo" data-demo="02_bayes_classifier/decision-rule"></div>

**Try this:**

1. Move the threshold \(t\) away from the Bayes boundary in both directions: the red area appears and the error curve below
   rises. Press *t = Bayes boundary* to reach the minimum.
2. Set the prior to 0.5: the boundary returns to 0.25, halfway between the means.
3. Give class 2 a std. dev. of 2: there are two Bayes boundaries, and no single threshold reaches the Bayes error.

*Slides: Bayesian Classifier (cont.) (decision rule), The Decision Rule in Pictures*

## Generative and discriminative modelling {#generative-discriminative}

The key aspect in designing a classifier is a good model of the posterior \(p(y|\boldsymbol x)\). (Feature vectors need not
have a fixed dimension -- speech signals of different length or samples with missing features are possible; the Bayes rule
still applies, only the models get harder.) There are two routes. **Generative** modelling estimates \(p(y)\) and
\(p(\boldsymbol x|y)\) -- what each class "looks like" -- and applies Bayes' rule (Gaussian classifier, naive Bayes).
**Discriminative** modelling estimates \(p(y|\boldsymbol x)\) directly and only cares about the boundary (logistic
regression). Both yield a posterior, so the Bayesian decision rule works with either.

The discriminative model in the demo is a **polynomial logistic regression**
\(p(y{=}1|\boldsymbol x) = \sigma(\boldsymbol\alpha^T\boldsymbol\phi(\boldsymbol x))\): the feature vector
\(\boldsymbol\phi(\boldsymbol x)\) holds all monomials \(x_1^a x_2^b\) with \(a+b\le\) degree (degree 1: \(x_1, x_2, 1\),
the linear boundary \(\boldsymbol\alpha^T\boldsymbol x+\alpha_0=0\); degree 2 adds \(x_1^2, x_1x_2, x_2^2\); in general
\((d+1)(d+2)/2\) parameters). It is fitted by Newton's method with a small L2 penalty. A higher degree bends the
boundary and always fits the training samples at least as well -- but with few samples it starts to model the noise:
the **leave-one-out error** (train without one sample, test on it, for every sample) shows how well the model generalizes.

<div class="pr-demo" data-demo="02_bayes_classifier/generative-discriminative"></div>

**Try this:**

1. Drag one blue dot far to the lower left: the blue Gaussian grows and the generative boundary bends, the logistic
   boundary barely moves -- it only reacts to samples near the boundary.
2. Add several orange squares in one corner: the generative model must describe them too (11 parameters), the
   discriminative one of degree 1 keeps 3.
3. Press *Few noisy samples* and raise the degree from 1 to 6: the boundary curls around single samples, the training
   error drops and the training log-likelihood climbs towards 0, while the leave-one-out curves (orange) get worse --
   overfitting. With 28 parameters for 18 samples the model can explain almost anything.

*Slides: Bayesian Classifier (cont.) (notes, generative vs. discriminative modeling)*

## Optimality: the average loss {#average-loss}

A **loss** \(l(y_1,y_2)\) is the price for assigning a feature vector of true class \(y_2\) to class \(y_1\) (first argument the
decision, second the truth). The \((0,1)\)-loss is 0 for a correct decision and 1 otherwise -- it counts errors. The true
class is unknown, so we weight each possible true class with its posterior: the **average loss** (conditional risk)

\[
\mathsf{AL}(\boldsymbol x,y) = \sum_{y'} l(y,y')\,p(y'|\boldsymbol x).
\]

With the \((0,1)\)-loss the term \(y'=y\) costs nothing and the others sum to \(1-p(y|\boldsymbol x)\), so
\(\operatorname{argmin}_y \mathsf{AL} = \operatorname{argmax}_y p(y|\boldsymbol x)\): the **Bayesian classifier is optimal** for
the \((0,1)\)-loss. The minimum \(1-\max_y p(y|\boldsymbol x)\) is the error probability at \(\boldsymbol x\); minimizing it for
every \(\boldsymbol x\) minimizes the overall error rate. "Optimal" assumes the true posteriors are known.

<div class="pr-demo" data-demo="02_bayes_classifier/average-loss"></div>

**Try this:**

1. With the slide example the average losses are 0.4, 0.7, 0.9: apple wins, and every bar equals \(1-p(y|\boldsymbol x)\).
2. Raise the cost of "decide apple, truth banana" to 5: deciding apple becomes expensive and pear wins, although apple
   still has the largest posterior.

*Slides: Optimality of the Bayesian Classifier, Optimality of the Bayesian Classifier (cont.)*

## Unequal costs move the threshold {#costs}

For two classes with \(l(y,y)=0\): \(\mathsf{AL}(x,1) = l(1,2)\,p(y{=}2|x)\) and \(\mathsf{AL}(x,2) = l(2,1)\,p(y{=}1|x)\), so

\[
\text{decide } y=1 \iff p(y{=}1|x) > \frac{l(1,2)}{l(1,2)+l(2,1)} =: \theta .
\]

The \((0,1)\)-loss gives \(\theta=\frac12\) -- the argmax rule is the special case of equal costs. If missing class 1 costs four
times more (\(l(2,1)=4\), \(l(1,2)=1\)), \(\theta = 0.2\) and, for equal priors and \(\mathcal N(x;-1,1)\) vs. \(\mathcal N(x;1.5,1)\),
the boundary moves from \(x=0.25\) to \(x=(0.625+\ln 4)/2.5 = 0.81\). Costs act exactly like a prior ratio.

<div class="pr-demo" data-demo="02_bayes_classifier/costs"></div>

**Try this:**

1. Check the slide numbers: \(l(2,1)=4\) gives \(\theta=0.2\) and the boundary 0.81. The minimum of the risk curve sits at
   the same place.
2. Set the costs equal again and change the prior instead: the boundary moves in the same way -- costs and priors are
   interchangeable.

*Slides: Optimality of the Bayesian Classifier (cont.) (conclusion), Unequal Costs Move the Threshold*

## The (0,1)-loss in practice {#surrogate-loss}

The \((0,1)\)-loss is **not convex and not differentiable**. With labels \(y\in\{-1,+1\}\), a score \(f(\boldsymbol x)\) and the
margin \(m = y\,f(\boldsymbol x)\) (positive = correct), it is a step: its gradient is zero almost everywhere, so gradient
descent gets no direction, and minimizing the training error directly is a combinatorial (in general NP-hard) problem. The
remedy is a **convex surrogate** that upper-bounds the step: the logistic loss \(\log_2(1+e^{-m})\) leads to logistic
regression (chapter 04), the hinge loss \(\max(0,1-m)\) to support vector machines (chapter 12), the exponential loss to
AdaBoost (chapter 21).

<div class="pr-demo" data-demo="02_bayes_classifier/surrogate"></div>

**Try this:** start at \(t=-2.5\) and press *Gradient step* repeatedly: the logistic loss walks \(t\) into the gap between the
classes. Watch the slope bars on the right: the slope of the training error is 0 everywhere except at the jumps.

*Slides: The (0,1)-Loss in Practice*

## Why other classifiers? {#estimation}

The Bayes rule is optimal -- but it needs the **true** prior and class densities ("How many apples exist in the world?").
We can only estimate them from \(m\) training samples, never from the test data. With 10 samples a class with only 2
samples gets a far too narrow fit, the boundary moves and a second boundary can appear. The error of a learned rule splits
into **Bayes error** (the overlap; a lower bound even for the true rule) plus **estimation error** (the price of imperfect
estimates, shrinking with more data). Fewer parameters mean less estimation error, but possibly a worse fit. The optimal
decision rule is known; everything that follows in this lecture is about *estimating* \(p(y|\boldsymbol x)\) well from limited
data.

<div class="pr-demo" data-demo="02_bayes_classifier/estimation"></div>

**Try this:**

1. At \(m=10\) press *New training set* several times: sometimes the fit is good, sometimes the orange curve is a spike with
   two boundaries. Compare the true error with 9.36 %.
2. Move to \(m=1000\): the dashed curves lie on the solid ones and the orange part of the bar vanishes.

*Slides: Geek Break "Why other classifiers? (1/2) We only have samples", "(2/2) Two kinds of error"*

## Check your understanding

??? question "What is the difference between \(p(\boldsymbol x|y)\) and \(p(y|\boldsymbol x)\)?"
    \(p(\boldsymbol x|y)\) describes how the features of class \(y\) are distributed (how often is an apple yellow?);
    \(p(y|\boldsymbol x)\) is the probability of the class given an observation (is this yellow fruit an apple?). Bayes' rule
    converts one into the other with the prior: \(p(y|\boldsymbol x) = p(y)\,p(\boldsymbol x|y)/p(\boldsymbol x)\).

??? question "Why can the evidence \(p(\boldsymbol x)\) be dropped in the decision rule?"
    It is the same for all classes, so dividing by it does not change which class has the largest value.

??? question "Why is the Bayesian classifier optimal, and with respect to what?"
    For the \((0,1)\)-loss the average loss of deciding \(y\) is \(1-p(y|\boldsymbol x)\); choosing the largest posterior
    minimizes it for every \(\boldsymbol x\), hence also the overall error rate -- provided the true posteriors are known.

??? question "A test has 80 % sensitivity. Why is a positive result in a screening of the general population often a false alarm?"
    If the disease is rare, the few true positives are swamped by the false alarms of the many healthy people:
    \(p(\text{ill}|\text{pos})\) is small although \(p(\text{pos}|\text{ill})\) is large.

??? question "How do unequal costs change the decision?"
    Decide class 1 if \(p(y{=}1|x) > \theta = l(1,2)/(l(1,2)+l(2,1))\). A more expensive miss of class 1 lowers \(\theta\) and
    moves the boundary so that more samples are assigned to class 1 -- the same effect as a larger prior.

??? question "If the Bayes rule is optimal, why do we need other classifiers?"
    It needs the true densities, which we only know through finite samples. Estimating them adds an estimation error, and
    the \((0,1)\)-loss cannot be minimized directly; the other methods are better ways to estimate the posterior or the
    boundary from limited data with convex losses.
