# 18 · Adaptive Segmentation of MRI Data

<div class="slide-links" markdown>
[Slides (PDF)](../slides/18_em_applications.pdf){ .btn } [Slides (PowerPoint)](../slides/18_em_applications.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - MRI intensities suffer from a smooth, multiplicative **bias field**; after a log transform it becomes an additive offset \(\beta_i\) per voxel.
    - Wells et al. (1996) model the log intensities as a Gaussian mixture over tissue classes whose means are shifted by the bias, \(\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)\), with a smooth Gaussian prior on \(\boldsymbol\beta\), and estimate the bias by MAP.
    - Labels and bias are a chicken-and-egg problem; EM breaks it: the **E-step** computes the tissue posteriors \(W_{i\Gamma}\), the **M-step** the bias \(\hat{\boldsymbol\beta}=\mathbf H\,\overline{\boldsymbol R}\).
    - \(\mathbf H\) is a **low-pass filter** (a Wiener filter): the bias estimate is a smoothed residual image. 5-10 iterations usually suffice.
    - Atlases and Markov random fields extend the prior; the EM skeleton stays the same.

## Segmenting MRI despite a bias field {#introduction}

Magnetic resonance imaging offers high spatial resolution and good soft-tissue contrast without ionizing radiation. Many
applications need its images **segmented**, i.e. every voxel classified into a tissue type (cerebrospinal fluid CSF, gray
matter GM, white matter WM). Two difficulties: MRI intensities are not normalized (there is nothing like the Hounsfield
units of CT), and they carry **intensity inhomogeneities** -- the bias field, caused by the RF coils and the acquisition
sequence. The same tissue then has different gray values in different parts of the image, and a plain intensity-based
ML segmentation mislabels whole regions.

This is a typical EM problem. The missing data are the tissue labels. *If the labels were known*, the bias would be a
smooth fit to the residuals -- easy. *If the bias were known*, we would classify the corrected intensities \(Y_i-\beta_i\)
-- also easy. Both are unknown, so EM alternates between them, and it keeps the label uncertainty (probabilities instead
of hard decisions), so early mistakes are not locked in.

*Slides: Introduction (and its three continuations), The Chicken-and-Egg Loop*

## The bias field model {#bias-model}

Let \(\tilde X_i\) be the unknown true intensity of voxel \(i\) and \(B_i\) the bias. The scanner multiplies:
\(X_i=\tilde X_i\cdot B_i\). Gaussian noise models and linear filters want an *added* disturbance, and the logarithm
provides it:

\[
Y_i=\log X_i=\log\tilde X_i+\beta_i,\qquad \beta_i=\log B_i,\qquad \boldsymbol\beta=(\beta_0,\dots,\beta_{n-1})^T,
\]

with \(n\) the number of voxels (millions in a 3-D scan). The price: a Gaussian on \(Y_i\) is a skewed log-normal density on
the raw intensity, and \(\log 0\) does not exist, so background voxels must be masked (homomorphic filtering, 1968).

<div class="pr-demo" data-demo="18_em_applications/scanline"></div>

**Try this:**

1. Drag the probe to the left CSF (\(s\approx5\)) and to the right CSF (\(s\approx95\)): the same tissue reads about 0.8 and 1.3
   -- the right CSF is almost as bright as the left GM (\(1.8\cdot0.8=1.44\)).
2. Switch to the log domain: the bias is now a smooth additive offset on a piecewise constant signal, and the CSF-GM gap is
   \(\log1.8=0.588\) everywhere.

*Slides: Bias Field Model, Bias Field Model: A 1-D Scanline, Geek Break "Why take the logarithm? (1/2) Products become sums", "(2/2) The price"*

## A smoothness prior for the bias {#smooth-prior}

The bias changes smoothly over the image. Wells models this with an \(n\)-dimensional zero-mean Gaussian prior
\(p(\boldsymbol\beta)=\mathcal N(\boldsymbol\beta;\boldsymbol 0,\mathbf\Psi_{\boldsymbol\beta})\) whose covariance correlates neighbouring voxels,
e.g. \((\mathbf\Psi_{\boldsymbol\beta})_{ij}\propto\exp(-(i-j)^2/(2l^2))\) -- the same form as the Gaussian kernel matrix. The
\(n\times n\) matrix is far too large to store or invert for millions of voxels; in practice a banded estimate is used.

<div class="pr-demo" data-demo="18_em_applications/prior_samples"></div>

**Try this:** compare \(l=2\) and \(l=25\): short correlation lengths give wiggly draws, long ones slowly varying fields that look
like a real bias. The white noise (gray) is what the prior rules out.

*Slides: Bias Field Model (cont.)*

## The Bayesian model {#bayesian-model}

Variables: \(Y_i\) the log intensity of voxel \(i\), \(\Gamma_i\) its tissue class, \(\mu_\Gamma\) and \(\psi_\Gamma\) the mean and the
*variance* of class \(\Gamma\) (scalars, the images have one channel). Given the bias, the voxels are independent and each
follows a Gaussian mixture over the tissue classes, with the means shifted by the bias:

\[
p(\boldsymbol Y|\boldsymbol\beta)=\prod_ip(Y_i|\beta_i),\qquad
p(Y_i|\beta_i)=\sum_\Gamma p(\Gamma)\,\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma).
\]

\(p(\Gamma)\) is a stationary prior (the same at every position). The bias is estimated by MAP -- Bayes' rule, the evidence
drops out:

\[
\hat{\boldsymbol\beta}=\operatorname*{argmax}_{\boldsymbol\beta}\ \log p(\boldsymbol Y|\boldsymbol\beta)+\log p(\boldsymbol\beta).
\]

Why the bias must be in the model: two tissues with means 1.0 and 1.5, \(\psi=0.1^2\), a voxel of tissue 1 with bias
\(\beta_i=0.35\) observed at \(Y_i=1.35\). Ignoring the bias, the log ratio of the densities is
\((0.15^2-0.35^2)/(2\cdot0.1^2)=-5\), so \(W_{i1}=1/(1+e^5)\approx0.007\) -- tissue 2, wrong. With the bias modelled the voxel
sits exactly on the shifted tissue-1 mean: log ratio \(+12.5\), correct.

<div class="pr-demo" data-demo="18_em_applications/ml_flip"></div>

**Try this:**

1. Uncheck *model the bias* and move \(\beta_i\) from 0 upwards: at \(\beta_i=0.25\) the ML decision flips to tissue 2.
2. Increase the class width \(\sqrt\psi\): the decision becomes less certain in both models -- noise and bias add up.

*Slides: Bayesian Approach, Bayesian Approach (cont.), Bias Breaks ML Segmentation, Bayesian Approach (cont.) (two slides)*

## The gradient: weights and a linear filter {#gradient}

At the MAP estimate the gradient of \(\log p(\boldsymbol Y|\boldsymbol\beta)+\log p(\boldsymbol\beta)\) vanishes. Only the term of voxel
\(i\) depends on \(\beta_i\); differentiating the log of the mixture produces the class posteriors

\[
W_{i\Gamma}=\frac{p(\Gamma)\,\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)}{\sum_{\Gamma'}p(\Gamma')\,\mathcal N(Y_i;\mu_{\Gamma'}+\beta_i,\psi_{\Gamma'})}
\]

-- the responsibilities of the EM chapter. With the **mean residual** \(\overline R_i=\sum_\Gamma W_{i\Gamma}\psi_\Gamma^{-1}(Y_i-\mu_\Gamma)\)
and the **mean inverse variance** \(\overline{\psi^{-1}}_i=\sum_\Gamma W_{i\Gamma}\psi_\Gamma^{-1}\), and \(-\mathbf\Psi_{\boldsymbol\beta}^{-1}\boldsymbol\beta\) from
the Gaussian prior:

\[
\nabla_{\boldsymbol\beta}\log p(\boldsymbol\beta|\boldsymbol Y)=\overline{\boldsymbol R}-\overline{\mathbf\Psi^{-1}}\boldsymbol\beta-\mathbf\Psi_{\boldsymbol\beta}^{-1}\boldsymbol\beta\stackrel!=\boldsymbol0
\quad\Rightarrow\quad
\hat{\boldsymbol\beta}=\mathbf H\,\overline{\boldsymbol R},\qquad \mathbf H=\big[\overline{\mathbf\Psi^{-1}}+\mathbf\Psi_{\boldsymbol\beta}^{-1}\big]^{-1}.
\]

This is linear only because the weights \(W_{i\Gamma}\) are held fixed -- they depend on \(\boldsymbol\beta\) themselves, hence the
iteration.

*Slides: Gradient Computation (and its three continuations)*

## The M-step is a low-pass filter {#lowpass}

Why is \(\hat{\boldsymbol\beta}=\mathbf H\overline{\boldsymbol R}\) smooth? For **one voxel** with prior variance \(s\) and residual
\(r=\beta+\)noise of variance \(\overline\psi\), the MAP estimate is \(\hat\beta=\frac{s}{s+\overline\psi}\,r\): a gain between 0 and 1,
ridge regression with \(\lambda=\overline\psi/s\). For **many voxels** with prior covariance \(\mathbf P\) and noise covariance
\(\mathbf N\), the same rule reads \(\hat{\boldsymbol\beta}=\mathbf P(\mathbf P+\mathbf N)^{-1}\boldsymbol r\) -- the Wiener filter; each row is a
smooth bump of weights. For **waves** \(\cos(\omega i)\), the gain is \(G(\omega)=S(\omega)/(S(\omega)+\overline\psi)\) with the power
spectrum \(S\) of the prior: long waves pass, short waves are removed. Smoothness in the prior means low-pass in the
estimate. Wells' practical form: \(\hat\beta_i=[\mathbf F\overline{\boldsymbol R}]_i/[\mathbf F\,\overline{\mathbf\Psi^{-1}}\boldsymbol1]_i\) with a
Gaussian low-pass \(\mathbf F\).

<div class="pr-demo" data-demo="18_em_applications/lowpass"></div>

**Try this:**

1. Slide values (\(l=15\), \(\sqrt s=0.3\), \(\sqrt{\overline\psi}=0.05\)): peak about 0.08, half maximum between voxels 43 and 57,
   weights sum to 0.999, \(G=\tfrac12\) at a period of about 25 voxels.
2. Increase the noise to \(\sqrt{\overline\psi}=0.15\): the bump widens and the cut-off moves to longer periods (about 30) --
   more noise, more smoothing.

*Slides: Gradient Computation (cont.), Geek Break "Why is \(\mathbf H\) a low-pass filter? (1/3) One voxel", "(2/3) Many voxels", "(3/3) Waves"*

## The EM algorithm on a scanline {#em-scanline}

The whole method is two update equations:

\[
\text{E-step: } W_{i\Gamma}\leftarrow\frac{p(\Gamma)\,\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)}{\sum_{\Gamma'}p(\Gamma')\,\mathcal N(Y_i;\mu_{\Gamma'}+\beta_i,\psi_{\Gamma'})},
\qquad
\text{M-step: } \hat{\boldsymbol\beta}\leftarrow\mathbf H\,\overline{\boldsymbol R}.
\]

Start with \(\boldsymbol\beta=\boldsymbol0\) (plain ML segmentation). The M-step smooths the residuals; misclassified voxels give residual
outliers of the wrong sign, which the filter damps, and the next E-step already fixes some labels. 5-10 iterations are
usually enough.

<div class="pr-demo" data-demo="18_em_applications/em_scanline"></div>

**Try this:**

1. Press *EM iteration* a few times: at iteration 0 the errors sit where the bias is largest (left GM, right CSF); after
   about five iterations they are gone and \(\hat{\boldsymbol\beta}\) follows the true bias. The slide's run reads 17, 11, …, 0; your
   numbers differ slightly because of the noise.
2. Uncheck *estimate the bias*: plain ML never improves.
3. Make the filter very narrow (\(\sigma_F=1\)) and reset: the bias estimate follows the residuals of the misclassified voxels
   and locks the errors in -- the smoothness prior is what makes the method work.

*Slides: The M-Step Is a Smoothing Filter, EM-Algorithm, EM-Algorithm (cont.)*

## Where is the Q-function? {#q-function}

The gradient derivation never mentioned \(Q\). It is there: for one voxel, \(\log p(Y_i|\beta_i)\) is the log of a sum and has
one peak per tissue explanation. The E-step at the current \(\beta_i\) replaces it by a *sum of logs*,
\(\sum_\Gamma W_{i\Gamma}\log\frac{p(\Gamma)\,\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)}{W_{i\Gamma}}\) (\(=Q+\)const), a parabola that touches
the curve from below. The M-step jumps to its top, \(\sum_\Gamma W_{i\Gamma}(Y_i-\mu_\Gamma)\). For the whole image every term of
\(Q(\boldsymbol\beta)\) is quadratic (Gaussian log densities, Gaussian prior), so with the weights frozen the M-step
\(\hat{\boldsymbol\beta}=\mathbf H\overline{\boldsymbol R}\) maximizes \(Q\) exactly -- and the posterior never decreases.

<div class="pr-demo" data-demo="18_em_applications/q_voxel"></div>

**Try this:** from \(\beta^{(0)}=0.15\) the steps are \(0.15\to0.312\to0.350\) with \(\log p\) going \(-1.231\to0.619\to0.691\), as on
the slide. Start at \(\beta^{(0)}=-0.1\): EM climbs into the other peak (the tissue-2 explanation) -- local, as always.

*Slides: Geek Break "Wells' \(Q\)-function (1/2) One voxel, two tissues", "(2/2) The whole image"*

## Results and model extensions {#results}

On real brain MRI the adaptive segmentation is much cleaner than the conventional one, the estimated bias field is
smooth, white-matter surfaces become coherent, and the bias estimate can also correct the image itself. Drawbacks of the
original method: the brain must be extracted first, neighbourhoods are ignored, and the model is purely intensity-based.
Extensions put more knowledge into the prior: **atlases** give position-dependent priors \(p_i(\Gamma)\), and **Markov random
fields** (Potts model) make label images with few, large regions likely,
\(p(\Gamma_1,\dots,\Gamma_n)\propto\exp(-\lambda\sum_{i\sim j}[\Gamma_i\ne\Gamma_j])\). In the E-step (mean field) each voxel's four
neighbours vote: \(W_{i\Gamma}\propto e^{\lambda n_\Gamma}\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)\) with soft counts
\(n_\Gamma=\sum_{j\sim i}W_{j\Gamma}\). Example: 3 CSF, 1 GM, 0 WM neighbours and \(\lambda=1\) give the prior \(0.84,0.11,0.04\).

<div class="pr-demo" data-demo="18_em_applications/em_image"></div>

**Try this:**

1. Iteration 0 is the ML segmentation of the synthetic checkerboard: whole corners are mislabeled where the bias is
   strong, as in panel (c) of the slide. Press *Run*: the bias is estimated and the checkerboard is recovered, panel (d).
2. Switch the left image to *corrected*: the bias-corrected image looks flat.
3. Increase the noise to 0.12: isolated wrong pixels appear. Set the MRF strength \(\lambda=1.5\) and reset: the neighbours
   vote them away.

*Slides: Introduction (cont.) (synthetic example), Results (and its two continuations), Model Extensions, Geek Break "Markov random fields (1/2) A prior on label images", "(2/2) How the neighbours vote", Model Extensions (cont.)*

## Check your understanding

??? question "What is the idea of combined MR segmentation and bias field correction?"
    Labels and bias are each easy to estimate if the other is known. Model both in one Bayesian model (GMM over tissues with
    bias-shifted means, Gaussian smoothness prior on the bias) and let EM alternate: soft labels, then bias, then labels, …

??? question "Why is the bias field modelled in the log domain?"
    The scanner multiplies the true intensity by the bias. The logarithm turns the product into a sum, so the bias becomes an
    additive offset that Gaussian models and linear filters can handle.

??? question "What is the E-step in this context?"
    The posterior tissue probabilities \(W_{i\Gamma}\propto p(\Gamma)\,\mathcal N(Y_i;\mu_\Gamma+\beta_i,\psi_\Gamma)\) of every voxel for the
    current bias estimate.

??? question "What is the M-step, and why is it a smoothing filter?"
    \(\hat{\boldsymbol\beta}=\mathbf H\overline{\boldsymbol R}\), with \(\mathbf H=[\overline{\mathbf\Psi^{-1}}+\mathbf\Psi_{\boldsymbol\beta}^{-1}]^{-1}\). Equivalently
    \(\mathbf P(\mathbf P+\mathbf N)^{-1}\): a Wiener filter that keeps the slowly varying waves the prior expects and removes the
    short ones; in practice a Gaussian low-pass applied to the residuals.

??? question "How can the update formulas be derived?"
    Set the gradient of the log posterior \(\log p(\boldsymbol Y|\boldsymbol\beta)+\log p(\boldsymbol\beta)\) to zero. With the weights
    \(W_{i\Gamma}\) held fixed the equation is linear in \(\boldsymbol\beta\); this is exactly maximizing EM's \(Q\)-function.
