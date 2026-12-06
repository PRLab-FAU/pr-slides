# Plan: the interactive companion book (GitHub Pages)

Goal: for every slide deck a chapter page on https://prlab-fau.github.io/pr-slides/ that explains each concept briefly and
lets the reader *play* with it -- including the basic concepts (features, priors, densities, decision boundaries ...), not
only the advanced ones. The slides link to the demos, the book links back to the slides (PDF and PowerPoint with speaker
notes). The former programming exercise becomes a demo page.

## Architecture

| Part | Where | What |
|---|---|---|
| Book text | `book/chapters/NN_name.md`, `book/index.md`, ... | Markdown (MkDocs), maths with MathJax (`\( \)`, `\[ \]`) |
| Page frame | `book/theme/` | custom MkDocs theme in the Pattern Recognition Lab look of agent-m (header with lab logo, panels, footer) |
| Demo library | `book/assets/prdemo.js` | dependency-free ES module: plots, controls, random numbers, small linear algebra |
| Demos | `book/demos/NN_name/<demo>.js` | one ES module per demo, `export function mount(el, PR)` |
| Demo loader | `book/assets/prdemo-loader.js` | mounts every `<div class="pr-demo" data-demo="NN_name/<demo>">` |
| Slide -> demo | `\demolink{NN_name}{anchor}` in a frame | "▶ Interactive demo" link in the slide corner (commands.tex) |
| Speaker notes | `%>` comment lines above each `\begin{frame}` | copied into the PowerPoint notes (scripts/build_pptx.py) |
| Build | `scripts/build_book.sh`, `.github/workflows/pages.yml` | slides (PDF, PPTX) + book -> GitHub Pages |

No server, no tracking, no build step for the demos: plain ES modules that run in the browser.

## Demo inventory (minimum per chapter; authors may add more)

| Ch. | Demos |
|---|---|
| 01 Introduction | classification pipeline (signal -> features -> class); sampling and quantization of a signal; Iris feature space: pick two features, see class overlap; k-NN on Iris (decision regions, k); training vs. test error / overfitting; ROC curve from a threshold |
| 02 Bayes | priors x class-conditional densities -> posteriors (1-D, sliders); decision boundary and Bayes error area; cost matrix moves the threshold; Bayes classifier vs. any other threshold (optimality) |
| 03 Logistic regression I | logistic function and log-odds; posterior of two Gaussians: equal covariances -> linear, different -> quadratic boundary (2-D, sliders); priors shift the boundary |
| 04 Logistic regression II | gradient descent / Newton on the log-likelihood with the boundary moving; cross-entropy loss surface; perceptron vs. logistic loss; separable data -> weights grow |
| 05 Naive Bayes | full vs. diagonal covariance: densities and boundaries; parameter count vs. dimension; Laplace smoothing of word counts |
| 06 Discriminant analysis I | Gaussian classifier (QDA vs. LDA with shared covariance); whitening step by step; LDA projection: nearest class mean after whitening |
| 07 Discriminant analysis II | Rayleigh quotient on the unit circle; Fisher vs. PCA direction with projections; PCA of a point cloud (variance explained); three stripes where PCA fails; ridge regression: lambda slider, shrinkage |
| 08 Norms | Lp unit balls (p slider incl. p < 1); cosine similarity; L1/L2/Linf line fit with a draggable outlier; lasso vs. ridge: constraint ball touching the contours; soft thresholding vs. shrinkage |
| 09 Perceptron | losses; one update; learning step by step and order dependence; updates vs. margin bound (done) |
| 10 MLP | XOR with two hidden units; universal approximation from bumps; small MLP trained by backprop on 2-D data (activation choice); vanishing gradients through layers |
| 11 Optimization | convex vs. non-convex (chord test); gradient descent with step size; narrow valley and condition number; Armijo backtracking; steepest descent in L1/L2/Linf/LP; Newton vs. gradient descent; momentum |
| 12 SVM I | maximum margin hard SVM on draggable points; margin 2/‖w‖; soft margin with C slider, slacks; hinge loss |
| 13 Optimization II | Lagrangian of a 1-D constrained problem; dual function as lower bound; duality gap; KKT: active vs. inactive constraint (drag the constraint) |
| 14 SVM II | dual SVM by SMO step by step; support vectors and alpha values; leave-one-out and support vectors |
| 15 Kernels | lifting x -> (x, x^2) makes 1-D data separable; kernel SVM / kernel perceptron with RBF and polynomial kernels (width, degree); kernel matrix; kernel PCA |
| 16 LapSVM | two moons with few labels: supervised vs. graph-Laplacian (manifold) regularization; graph construction (k-NN graph, width) |
| 17 EM | GMM fitted by EM step by step in 2-D (E-step responsibilities, M-step); log-likelihood never decreases; initialization dependence |
| 18 EM applications | 1-D/2-D intensity "image" with a smooth bias field: EM segmentation with and without bias correction |
| 19 ICA | mixing two sources (mixing matrix sliders); whitening; rotation angle vs. kurtosis / non-Gaussianity; Gaussian sources cannot be separated |
| 20 Model assessment | bias-variance with polynomial fits over resampled data sets; cross-validation and bootstrap; ROC/threshold; no free lunch illustration |
| 21 AdaBoost | boosting decision stumps step by step (sample weights, alpha_t); training error bound; exponential vs. 0/1 loss |
| Exercise | k-NN toolbox: fit/predict, k, distance (done) |

## Steps

1. Framework: MkDocs with the lab theme, demo library and loader, `\demolink`, speaker notes in the PPTX. (done)
2. Reference chapter 09 and the exercise page. (done)
3. All other chapters: text + demos + `\demolink` on the matching slides (parallel, one author per chapter group;
   see AUTHORING.md).
4. CI on GitHub: build all chapter PDFs and PPTX (TeX Live container), build the book, publish both on GitHub Pages.
5. README for the GitHub repository; move the repository to github.com/PRLab-FAU/pr-slides.
6. Check every page in a browser (demos load, no console errors, mobile width).
