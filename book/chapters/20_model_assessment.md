# 20 · Model Assessment

<div class="slide-links" markdown>
[Slides (PDF)](../slides/20_model_assessment.pdf){ .btn } [Slides (PowerPoint)](../slides/20_model_assessment.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - No Free Lunch: averaged over all possible problems, every learner has the same off-training-set error. Any advantage comes from assumptions that match the problem.
    - In regression the expected error splits additively into \((\text{bias})^2 + \text{variance} + \sigma^2\); flexible models trade bias for variance.
    - In classification bias and variance interact multiplicatively: a bias on the correct side of the threshold is forgiven, variance is not.
    - Jackknife (leave one out) and bootstrap (draw with replacement) estimate bias and variance of an estimator from a single sample.
    - Cross-validation gives honest error estimates -- but only if *every* learning step, including feature selection, stays inside the loop.

## No Free Lunch {#no-free-lunch}

The course has introduced many classifiers -- cheap ones, ones with prior knowledge, linear and non-linear ones, ones that are
optimal for a certain cost function. Is any of them better *in general*? The **No Free Lunch theorem** says no. For a cost
function \(f\) from the set \(\mathcal F\) of all possible functions, an algorithm \(A\) and the cost values \(c_m\) seen after
\(m\) evaluations, the performance is \(P(c_m\,|\,f,m,A)\), and for any two algorithms

\[
\sum_f P(c_m\,|\,f,m,A_1) = \sum_f P(c_m\,|\,f,m,A_2).
\]

Consequences: without prior assumptions about the problem there is no overall superior or inferior classifier; be sceptical of
studies that claim general superiority; focus on what matters for the problem at hand -- prior information, the data
distribution, the amount of training data and the cost function.

*Slides: No Free Lunch, No Free Lunch (cont.)*

## Off-training-set error {#off-training-set}

The honest measure of generalization is the error on inputs that were **not** in the training set \(\mathcal D\). For a target
function \(F\) and the \(k\)-th learning algorithm,

\[
E_k\{e\,|\,F,m\} = \sum_{\boldsymbol x\notin\mathcal D} p(\boldsymbol x)\,\big[1 - \delta(F(\boldsymbol x), h(\boldsymbol x))\big]\,p_k(h(\boldsymbol x)\,|\,\mathcal D).
\]

The slides prove No Free Lunch with a small table: the training labels are fixed and three inputs \(\boldsymbol x_a,\boldsymbol x_b,\boldsymbol x_c\)
remain, so \(2^3 = 8\) targets are possible. Whatever a learner predicts on them, it is right on exactly half of the 24
cases. A learner can only be better than average on some problems by being worse on others.

<div class="pr-demo" data-demo="20_model_assessment/nfl"></div>

**Try this:**

1. Change the predictions of \(A_1\) and \(A_2\) to any pattern: with no assumption both stay at 12 errors in 24 cases.
2. Switch to the assumption \(F = (+,+,+)\) has probability ½. Now \(A_1 = (+,+,+)\) has 28.6 % error -- and a learner
   predicting \((-,-,-)\) has 71.4 %. An inductive bias helps only if it matches the problem.

*Slides: Off-Training Set Error, Off-Training Set Error (cont.)*

## Bias and variance {#bias-variance}

Since there is no universally best classifier, we ask how well an algorithm is *aligned* with a given problem. Picture a
dartboard: the centre is the true value \(F(\boldsymbol x)\); every dart is the prediction \(g(\boldsymbol x;\mathcal D_k)\)
of a model trained on a different training set \(\mathcal D_k\). The **bias** is the distance from the mean of the darts to
the centre (accuracy of the match), the **variance** is the spread of the darts around their mean (precision, stability).
The randomness is over training sets: one trained model is one dart.

*Slides: Bias and Variance, Bias and Variance (cont.)*

## Bias and variance for regression {#bias-variance-regression}

At a fixed input \(\boldsymbol x\), averaged over training sets,

\[
E_{\mathcal D}\big\{(g(\boldsymbol x;\mathcal D) - F(\boldsymbol x))^2\big\}
= \underbrace{\big(E_{\mathcal D}\{g(\boldsymbol x;\mathcal D)\} - F(\boldsymbol x)\big)^2}_{(\text{bias})^2}
+ \underbrace{E_{\mathcal D}\big\{(g(\boldsymbol x;\mathcal D) - E_{\mathcal D}\{g(\boldsymbol x;\mathcal D)\})^2\big\}}_{\text{variance}} .
\]

The proof adds and subtracts the mean prediction \(\bar g\); the cross term vanishes because the deviations from the mean
average to zero (toy numbers of the slides: \(0.122 = 0.090 + 0.032\)). With noisy labels \(y = F(\boldsymbol x) + \varepsilon\)
a third term appears, the noise floor \(\sigma^2\) that even the perfect model cannot remove. Flexible models have low bias
but high variance, rigid ones the opposite; only prior knowledge about the problem reduces both.

<div class="pr-demo" data-demo="20_model_assessment/biasvar"></div>

**Try this:**

1. Degree 1 and 2 underfit (large bias; degree 2 does not help because \(\sin 2\pi x\) is point-symmetric about \(x = 0.5\)).
   Degree 3 is the optimum, about \(0.13\) as in the simulation on the slide.
2. Degree 9 interpolates all ten points: the bias is zero, but the light blue fits jump wildly -- the variance explodes.
3. Reduce the noise \(\sigma\): the variance shrinks for every degree and the optimum moves to higher degrees.

*Slides: Bias and Variance for Regression, Geek Break "Bias² + variance (1/3)--(3/3)", Bias and Variance for Regression
(cont.)*

## Bias and variance for classification {#bias-variance-classification}

In a two-class problem the target is the posterior \(F(\boldsymbol x) = p(y = 1\,|\,\boldsymbol x)\), and with equal priors the
Bayes decision \(y_B\) uses the threshold \(0.5\). What matters is only on which side of \(0.5\) the learned discriminant
\(g(\boldsymbol x;\mathcal D)\) falls. If \(g\) is Gaussian over the training sets, the probability of deciding differently
from the Bayes classifier is

\[
p(g(\boldsymbol x;\mathcal D) \ne y_B) = \Phi\Big[\underbrace{\operatorname{sgn}\big(F(\boldsymbol x) - \tfrac12\big)\big(E_{\mathcal D}\{g(\boldsymbol x;\mathcal D)\} - \tfrac12\big)}_{\text{boundary bias}}\;\operatorname{var}(g(\boldsymbol x;\mathcal D))^{-1/2}\Big],
\qquad \Phi(t) = \frac{1}{\sqrt{2\pi}}\int_t^\infty e^{-u^2/2}\,\mathrm du .
\]

Bias and variance *multiply*. If the mean is on the correct side, less variance always helps; if it is on the wrong side,
variance even helps. Any mean on the correct side is fine, however far from \(F(\boldsymbol x)\): bias is forgiven, variance
is not -- which is why naive Bayes works despite poor probability estimates and why averaging classifiers (bagging,
boosting) helps. Variance generally dominates bias in classification.

<div class="pr-demo" data-demo="20_model_assessment/boundary"></div>

**Try this:** with \(F(\boldsymbol x) = 0.7\) and \(E_{\mathcal D}\{g\} = 0.6\), compare \(\sigma = 0.05\) (error 0.023) and
\(\sigma = 0.2\) (0.31). Then set \(E_{\mathcal D}\{g\} = 0.4\): now \(\sigma = 0.05\) gives 0.977 and \(\sigma = 0.2\) only 0.69 --
the numbers of the slide.

*Slides: Bias and Variance for Classification, Bias and Variance for Classification (cont.)*

## Resampling and the jackknife {#jackknife}

For a new problem the distributions are unknown, and we have only one sample \(X = (x_1,\dots,x_m)\). Resampling creates many
data sets from it to estimate the bias and variance of an estimator \(\phi_m(X)\) of a parameter \(\theta\). The
**jackknife** leaves out one sample at a time (\(X_{(i)}\), exactly \(m\) sets) and forms the *pseudovalues*

\[
\mathrm{PS}_i(X) = m\,\phi_m(X) - (m-1)\,\phi_{m-1}(X_{(i)}) .
\]

If the bias shrinks like \(a/m\), \(\mathrm{PS}_i\) is the straight line through \(\phi_{m-1}\) and \(\phi_m\) over \(1/m\),
extrapolated to \(m = \infty\): the \(a/m\) term cancels. The pseudovalues are treated as independent samples with mean
\(\theta\): \(\mu_{\mathrm{PS}} = \frac1m\sum_i\mathrm{PS}_i\) is the bias-corrected estimate, \(\sigma^2_{\mathrm{PS}}/m\) its
variance. For the sample mean the pseudovalues are the data themselves; for the variance with \(1/m\) their mean is exactly
the unbiased variance with \(1/(m-1)\).

<div class="pr-demo" data-demo="20_model_assessment/jackknife"></div>

**Try this:**

1. Compare with the Geek Break: \(X = (1,2,4,5,7,11)\), \(\phi_6 = 11\), pseudovalues \(19.2, 10.8, 1.2, 0, 4.8, 43.2\), mean
   \(13.2\) = the unbiased variance.
2. Drag the outlier \(x_6 = 11\) further out: the leave-one-out values hardly move, but the pseudovalues magnify their
   differences by \(m - 1\).
3. Switch to the *mean*: the pseudovalues are exactly the samples.

*Slides: Resampling for Estimating Statistics, Jackknife, Geek Break "Jackknife (1/3)--(3/3)", Jackknife (cont.)*

## The bootstrap {#bootstrap}

A **bootstrap** data set draws \(m\) points from the sample *with replacement*; this is repeated independently \(B\) times.
From the replicates \(\hat\theta^B_1,\dots,\hat\theta^B_B\):

\[
\mu_{\mathrm{BS}} = \frac1B\sum_{b=1}^B\hat\theta^B_b, \qquad
\sigma^2_{\mathrm{BS}} = \frac{1}{B-1}\sum_{b=1}^B(\hat\theta^B_b - \mu_{\mathrm{BS}})^2, \qquad
\mathrm{bias}_{\mathrm{BS}} = \mu_{\mathrm{BS}} - \phi_m(X).
\]

A fixed sample is missed by all \(m\) draws with probability \((1 - \frac1m)^m \to e^{-1} = 0.368\): every bootstrap set
contains only about 63.2 % distinct samples. The left-out, *out-of-bag* samples form a free test set (Efron's .632 estimator,
the OOB error of bagging and random forests). A larger \(B\) only removes the Monte-Carlo error: \(\mu_{\mathrm{BS}}\) converges
to the ideal bootstrap value *for this sample*, not to the true \(\theta\). The jackknife, in contrast, needs exactly \(m\)
repetitions.

<div class="pr-demo" data-demo="20_model_assessment/bootstrap"></div>

**Try this:**

1. Compare \(\mathrm{bias}_{\mathrm{BS}}\) with the theoretical bias \(-\phi_m/m\) of the variance estimator, and the
   out-of-bag share with \((1-\frac1m)^m = 35.8\,\%\) for \(m = 20\).
2. Press *New sample X* a few times: the true \(\theta = 1\) is sometimes outside the 95 % interval -- resampling cannot repair
   an unlucky sample. Increasing \(B\) only makes the histogram smoother.

*Slides: Bootstrap, Geek Break "Bootstrap (1/3)--(3/3)", Bootstrap (cont.)*

## Estimating and comparing classifiers {#comparing-classifiers}

We estimate the generalization rate of a classifier for two reasons: to see whether it is good enough to be useful, and to
compare it with a competing design. Two things to keep in mind: a classifier with a score has a whole family of operating
points (threshold, ROC curve; see Introduction), and a measured error rate is itself a random number. On \(m_t\) test
samples it is a binomial estimate with standard deviation

\[
\sigma = \sqrt{e(1-e)/m_t} ,
\]

e.g. \(e = 0.1\) on 100 samples gives \(\sigma = 0.03\), about \(\pm 6\) percentage points at 95 %. Differences of a few points
on small test sets are often not significant; to compare two classifiers on the same test set, McNemar's test looks only at
the samples where they disagree.

<div class="pr-demo" data-demo="20_model_assessment/roc"></div>

**Try this:** move the threshold along the ROC curve and watch TPR and FPR trade off. Then set the error to about 0.1 and
change \(m_t\) from 100 to 1000: the error bar shrinks only by \(\sqrt{10}\).

*Slides: Estimating and Comparing Classifiers, Cross-Validation (cont.)*

## Cross-validation {#cross-validation}

In **\(K\)-fold cross-validation** the data are split into \(K\) disjoint parts of size \(m/K\); each part is used once as test
set while the other \(K-1\) parts train the classifier. Every sample is tested exactly once by a classifier that never saw it,
and training and test sets stay disjoint. \(K = m\) is leave-one-out, the jackknife estimate of the accuracy; \(K = 5\) or
\(10\) is the usual compromise. A validation set can also decide *when to stop* training: the training error keeps falling,
the validation error first falls and then rises again -- stop at its minimum (early stopping).

<div class="pr-demo" data-demo="20_model_assessment/crossval"></div>

**Try this:**

1. At \(k = 1\) the training error is 0, but the CV error is far higher and close to the true error -- the training error is
   useless for model selection.
2. Compare the \(k\) that CV picks with the minimum of the blue curve, and try different \(K\) and new samples: the CV curve
   is noisy, as the orange band of one binomial \(\sigma\) predicts.

*Slides: Cross-Validation, Cross-Validation (cont.)*

## Leakage and nested cross-validation {#leakage}

Cross-validation is only honest if **no** step of the training sees the test fold -- not even preprocessing or feature
selection. On pure noise (60 samples, 10 000 random features, random labels) selecting the 20 features with the most
different class means on *all* samples and then running 5-fold CV reports about 96 % accuracy; doing the selection inside
each training fold gives the true 50 %. The same holds for hyperparameters: choosing \(\lambda\) or \(k\) by the CV error also
learns from the test folds. **Nested cross-validation** picks the hyperparameters in an inner loop on the training part only;
the outer loop measures the error of the whole procedure. With medical data, split by patient, not by image or slice.

<div class="pr-demo" data-demo="20_model_assessment/leakage"></div>

**Try this:** run with \(d = 10\,000\) and then with \(d = 100\). The fewer noise features there are to choose from, the
smaller the leak -- but it never disappears.

*Slides: Geek Break "Leakage (1/2)", "Leakage (2/2)"*

## Double descent {#double-descent}

The U-shaped curve suggests never to use more parameters than samples -- yet huge networks do exactly that. In a linear
regression with \(m = 20\) samples on the first \(p\) of 2000 features, infinitely many \(\boldsymbol\theta\) fit the data
exactly once \(p \ge m\); take the one with the smallest \(\|\boldsymbol\theta\|_2\) (pseudo-inverse). The test error rises
towards the *interpolation threshold* \(p = m\) and falls again beyond it -- here even below the classical optimum. The
decomposition still holds: the peak is pure variance (exactly one \(\boldsymbol\theta\) fits all points including their
noise), and for \(p \gg m\) the minimum-norm solution spreads the weight over many features, an implicit regularization like
ridge regression with a small \(\lambda\).

<div class="pr-demo" data-demo="20_model_assessment/doubledescent"></div>

**Try this:** find the classical minimum (\(p = 3\), \(0.66\) on the slide) and the second descent (about \(0.62\) for several hundred
features). Increase \(R\) to make the curves smoother; the value at \(p = 20\) stays unstable because the variance there is
enormous.

*Slides: Geek Break "Double descent (1/2)", "Double descent (2/2)"*

## Check your understanding

??? question "What does the No Free Lunch theorem say, and what does it not say?"
    Averaged over all possible target functions, all learners have the same off-training-set performance. It does not say that
    all learners are equally good on the problems we care about -- these have structure, and a learner whose assumptions match
    that structure wins.

??? question "What do bias and variance mean?"
    Bias: how far the average prediction (over training sets) is from the truth -- the accuracy of the match. Variance: how
    much the prediction changes from training set to training set -- its stability.

??? question "How does the bias-variance relation differ between regression and classification?"
    Regression: additive, error \(= (\text{bias})^2 + \text{variance} + \sigma^2\). Classification: multiplicative and
    non-linear through \(\Phi\); the sign of the boundary bias decides whether variance hurts or helps, and low variance is
    generally most important.

??? question "How can you estimate bias and variance of an estimator from a single sample?"
    Jackknife: compute the estimator on the \(m\) leave-one-out sets, form pseudovalues, use their mean (bias-corrected
    estimate) and variance\(/m\). Bootstrap: compute it on \(B\) sets drawn with replacement; mean, variance and
    \(\mu_{\mathrm{BS}} - \phi_m(X)\) of the replicates.

??? question "What is cross-validation and how can it be used to train a classifier?"
    Split the data into \(K\) folds, train on \(K-1\), test on the remaining one, rotate, and average the errors. It is used to
    select hyperparameters or model complexity and to decide when to stop training -- with all learning steps, including
    feature selection, inside the loop (nested CV for hyperparameters).

??? question "Why does the bootstrap contain only about 63 % distinct samples?"
    Each sample is missed by one draw with probability \(1 - 1/m\), by all \(m\) independent draws with probability
    \((1-1/m)^m \to e^{-1} \approx 0.368\).
