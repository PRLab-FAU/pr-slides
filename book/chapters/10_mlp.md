# 10 · Multi-Layer Perceptrons

<div class="slide-links" markdown>
[Slides (PDF)](../slides/10_mlp.pdf){ .btn } [Slides (PowerPoint)](../slides/10_mlp.pptx){ .btn }
</div>

!!! abstract "In this chapter"
    - A multi-layer perceptron (MLP) stacks layers of perceptrons; the hidden layers learn a feature transform -- with two
      hidden units, XOR becomes linearly separable.
    - One hidden layer of sigmoids can approximate every continuous function (universal approximation), but the theorem says
      nothing about how many units are needed or how to find the weights.
    - Backpropagation is gradient descent on the training error; the sensitivities \(\delta\) are passed backwards with
      \(\delta_j^{(l)} = f'(\text{net}_j^{(l)})\sum_k w_{jk}^{(l+1)}\delta_k^{(l+1)}\), and every update is
      \(\Delta w_{ij}^{(l)} = \eta\,\delta_j^{(l)} y_i^{(l-1)}\).
    - The gradient is a product of one factor \(f'\,w\) per layer: with sigmoids it vanishes geometrically in deep networks.
    - A gradient by backpropagation costs about three forward passes, independent of the number of weights; finite
      differences need one pass per weight and are inexact.

## From neurons to networks {#physiological-motivation}

Artificial neural networks are loosely inspired by biological neurons: the dendrites collect signals from other cells, the
cell body combines them, and if the excitation is strong enough the neuron fires along its axon. In the model, the synaptic
strengths become **weights**, the summation becomes the **net input**, and the firing threshold becomes a **bias** followed
by an **activation function**. The model is a strong simplification -- no spikes, no timing, no chemistry.

Neural networks came in three waves: the perceptron (1958) ended when Minsky and Papert showed that one layer cannot learn
XOR (1969); backpropagation (1986) started the second wave, which lost against the convex support vector machine in the
1990s; the third wave started in 2012 with AlexNet, trained on two GPUs with 1.2 million images. Gradient training needs a
lot of data and compute, and compute per chip only doubles every two years.

*Slides: Physiological Motivation, Geek Break "Three waves of neural networks"*

## Topology and notation {#topology}

An MLP has an input layer \(l = 0\) with \(\boldsymbol y^{(0)} = \boldsymbol x\), hidden layers \(l = 1,\dots,L-1\) and
an output layer \(L\); layer \(l\) has \(M^{(l)}\) units, and every unit is connected to all units of the next layer. The
notation is used in every formula of this chapter:

- \(y_j^{(l)}\): output of unit \(j\) in layer \(l\),
- \(w_{ij}^{(l)}\): weight from unit \(i\) of layer \(l-1\) to unit \(j\) of layer \(l\) (first index: source, second
  index: target, superscript: layer of the target),
- \(w_{0j}^{(l)}\): bias of unit \(j\).

Each unit is a perceptron; a network with many hidden layers is called **deep**.

*Slides: Multi-Layer Perceptrons*

## Why hidden layers? XOR {#xor}

The XOR problem has the class-1 samples \((0,0)\) and \((1,1)\) and the class-2 samples \((1,0)\) and \((0,1)\): no single line
separates them, so a single perceptron fails. Two hidden units with a step activation \(f\) help:

\[
y_1^{(1)} = f(x_1 + x_2 - 0.5)\ \text{(OR)},\qquad y_2^{(1)} = f(x_1 + x_2 - 1.5)\ \text{(AND)},\qquad
y^{(2)} = f(y_1^{(1)} - y_2^{(1)} - 0.5).
\]

In the hidden space \((y_1^{(1)}, y_2^{(1)})\) both orange samples land on the same point \((1,0)\), and the line
\(y_1^{(1)} - y_2^{(1)} = 0.5\) separates the classes. The hidden layer has computed a feature transform -- the same idea as
lifting the data by hand in logistic regression, only now the transform can be learned.

<div class="pr-demo" data-demo="10_mlp/xor"></div>

**Try this:**

1. Check one case by hand: input \((1,0)\) gives OR = 1, AND = 0, output \(f(1 - 0 - 0.5) = 1\).
2. Move \(b_2\) (AND) below 1: now \((1,0)\) and \((1,1)\) both map to the hidden point \((1,1)\), and no output line can
   separate them.
3. Switch to the sigmoid activation and lower the steepness to \(s = 3\): the hidden points move away from the corners, but
   the classes stay separable; at \(s = 1\) they almost merge. A differentiable activation is what makes learning these
   weights possible.

*Slides: Why Hidden Layers? XOR*

## Universal approximation {#universal-approximation}

Is one hidden layer enough for *every* problem? Take one input \(x\in[0,1]\), \(M\) hidden sigmoid units and a linear output,
\(\hat f(x) = \sum_{j=1}^M c_j\, g\big(w_j(x - b_j)\big)\) with \(g(z) = 1/(1+e^{-z})\). A large weight \(w\) makes
\(g(w(x-b))\) almost a **step** at \(b\). Two steps with output weights \(+c\) and \(-c\) make a **bump** of height \(c\)
between \(l\) and \(r\). Cut \([0,1]\) into \(K\) intervals, put one bump (two hidden units) on each, as high as the target at
the interval centre -- a staircase that approximates any continuous function as \(K\) grows. This is the universal
approximation theorem (Cybenko 1989, Hornik 1991).

<div class="pr-demo" data-demo="10_mlp/bumps"></div>

**Try this:**

1. For \(\sin(2\pi x)\) the largest error is \(0.25\) for \(K = 6\); double \(K\) twice and compare with the slide
   (\(0.13\), \(0.07\)): the error halves when \(K\) doubles.
2. Choose the view *two steps → one bump* with \(l = 0.3\), \(r = 0.6\), \(w = 10\): the bump only reaches \(0.64\). How steep
   must \(w\) be for a height above \(0.95\)?
3. Set \(c\) small (soft sigmoids): the bumps overlap and the approximation gets smooth but biased. The theorem says nothing
   about how many units you need, how to find the weights, or how the network generalizes.

*Slides: Geek Breaks "Universal approximation (1/3) Steep sigmoids are steps", "(2/3) Two steps make a bump", "(3/3) Many
bumps, any shape"*

## Activation functions {#activation-functions}

Every unit computes its net input and passes it through an activation function:

\[
\text{net}_j^{(l)} = \sum_{i=1}^{M^{(l-1)}} y_i^{(l-1)} w_{ij}^{(l)} - w_{0j}^{(l)},\qquad y_j^{(l)} = f(\text{net}_j^{(l)}).
\]

The bias enters with a minus sign (a threshold); equivalently, it is the weight of an extra constant input \(-1\). A single
sigmoid unit is exactly logistic regression. With the linear activation all layers collapse into one linear map.

For learning, the **derivative** matters: every sensitivity of backpropagation contains the factor \(f'(\text{net})\). The
sigmoid has \(f' = f(1-f) \le \frac14\) and almost \(0\) for \(|\text{net}| > 4\) (saturation); tanh has \(f' = 1 - f^2 \le 1\);
ReLU \(f(z) = \max(0, z)\) has \(f' \in \{0, 1\}\). The step function has \(f' = 0\) everywhere except at the jump -- it gives
backpropagation no signal, which is why the perceptron learns from mistakes instead.

<div class="pr-demo" data-demo="10_mlp/activations"></div>

**Try this:**

1. At \(\text{net} = 0\) the sigmoid slope is \(\frac14\); ten such factors give \((\frac14)^{10}\approx 10^{-6}\).
2. Move to \(\text{net} = 4\): the sigmoid is saturated, \(f' \approx 0.018\). Where is tanh's slope still above \(0.5\)?
3. Turn on *show step and linear*: one derivative is always \(0\), the other always \(1\) -- but a linear network cannot
   learn XOR.

*Slides: Multi-Layer Perceptrons (cont.), Activations and Derivatives*

## Backpropagation {#backpropagation}

Training means gradient descent on the error, here the mean squared error over the output units, with target \(t_k\):

\[
\Delta w_{ij}^{(l)} = -\eta\,\frac{\partial\varepsilon}{\partial w_{ij}^{(l)}},\qquad
\varepsilon_{\text{MSE}} = \frac12\sum_{k=1}^{M^{(L)}}\big(t_k - y_k^{(L)}\big)^2 .
\]

The error is only known at the output, so the weights are corrected **backwards**. With the sensitivity
\(\delta_j^{(l)} = -\partial\varepsilon/\partial\text{net}_j^{(l)}\) the chain rule gives

\[
\delta_k^{(L)} = (t_k - y_k^{(L)})\,f'(\text{net}_k^{(L)}),\qquad
\delta_j^{(l)} = f'(\text{net}_j^{(l)})\sum_{k=1}^{M^{(l+1)}} w_{jk}^{(l+1)}\delta_k^{(l+1)},\qquad
\Delta w_{ij}^{(l)} = \eta\,\delta_j^{(l)}\,y_i^{(l-1)} .
\]

A hidden unit has no target; its sensitivity is the weighted sum of the sensitivities of the layer above -- the error flows
backwards through the same weights. The algorithm: (1) forward pass, store all nets and outputs; (2) \(\delta\) at the
output; (3) recursion backwards, layer by layer; (4) update all weights. The demo reproduces the numbers of the slide
*Backpropagation by Hand*: \(\boldsymbol x = (1, 0)^T\), sigmoid units, zero biases, \(t = 1\).

<div class="pr-demo" data-demo="10_mlp/backprop"></div>

**Try this:**

1. Recompute one value yourself: \(\delta^{(2)} = (1 - 0.5609)\cdot 0.5609\cdot 0.4391 = 0.1081\), and
   \(\delta_1^{(1)} = 0.6225\cdot 0.3775\cdot 1\cdot 0.1081 = 0.0254\).
2. The weights from \(x_2\) get no update: zero input, zero update. Set \(x_2 = 1\) and they move too.
3. Press *Apply update* ten times: the output approaches the target and the updates shrink, because \(t - y\) shrinks.
   Why does hidden unit 2 get a negative \(\delta\)?

*Slides: Backpropagation Algorithm, Backpropagation Algorithm (cont.), Backpropagation by Hand*

## Backpropagation at work {#training}

Repeating forward pass, backward pass and update over a training set trains the whole network. Here a network with two
inputs, \(M^{(1)}\) hidden units and one sigmoid output is trained with the MSE on 2-D data (gradient on the average error
over all samples per step). The decision boundary is where the output crosses \(0.5\).

<div class="pr-demo" data-demo="10_mlp/train"></div>

**Try this:**

1. XOR blobs with 2 hidden units: often enough, sometimes stuck in a poor local minimum -- press *New initialization*. The
   error surface of an MLP is not convex.
2. Circle with 1 hidden unit: a single hidden unit gives a single line. How many units do you need for a closed boundary?
3. Switch the hidden activation to sigmoid: training is slower (\(f' \le \frac14\)). With ReLU, some units may die (always
   \(0\), derivative \(0\)).

*Slides: Backpropagation Algorithm (cont.), Lessons Learned*

## Vanishing gradients {#vanishing-gradients}

The recursion multiplies one factor \(f'(\text{net})\,w\) per layer. For a chain of one-neuron layers

\[
\delta^{(1)} = \delta^{(L)}\prod_{l=1}^{L-1} f'(\text{net}^{(l)})\,w^{(l+1)} ,
\]

and with the sigmoid (\(f'\le\frac14\)) and \(|w|\approx 1\) ten layers give \((\frac14)^{10}\approx 10^{-6}\); with large
weights the product explodes instead. The demo repeats the experiment of the slide in a real network (here with 32 units per
layer): the first layers of a deep sigmoid network get practically no gradient, tanh decays mildly, ReLU keeps it alive.
Remedies: ReLU, an initialization with weight variance \(1/n\) (Glorot) or \(2/n\) for ReLU (He), residual connections
\(\boldsymbol y^{(l)} = \boldsymbol y^{(l-1)} + F(\boldsymbol y^{(l-1)})\), and normalization layers. The effect was
identified by Sepp Hochreiter in 1991 and led to the LSTM.

<div class="pr-demo" data-demo="10_mlp/vanishing"></div>

**Try this:**

1. With 20 layers, the sigmoid loses a factor of about \(0.23\) per layer -- compare the tags in the lower right and the bar chart with the slide (\(10^{-12}\)
   at layer 1).
2. Increase the weight gain to 4: the sigmoid still vanishes (\(f'\) is too small), but ReLU now explodes.
3. Turn on residual connections: the skip path adds the identity to every factor, and the sigmoid gradient no longer
   vanishes (without normalization it may even grow).

*Slides: Geek Breaks "Vanishing gradients (1/3) A chain of one-neuron layers", "(2/3) In a real network", "(3/3) History and
remedies"*

## Gradients are products: the matrix form {#matrix-notation}

Without activation functions, fully connected layers are matrix multiplications:
\(\hat{\boldsymbol y} = \mathbf W_3\mathbf W_2\mathbf W_1\boldsymbol x\) with loss
\(L(\boldsymbol\theta) = \frac12\|\mathbf W_3\mathbf W_2\mathbf W_1\boldsymbol x - \boldsymbol y\|_2^2\). The layers fuse into
one matrix \(\mathbf W = \mathbf W_3\mathbf W_2\mathbf W_1\) -- depth only pays off with nonlinear activations. The linear
network still shows the structure of the gradient. With the output error
\(\boldsymbol e = \mathbf W_3\mathbf W_2\mathbf W_1\boldsymbol x - \boldsymbol y\):

\[
\frac{\partial L}{\partial\mathbf W_3} = \boldsymbol e\,(\mathbf W_2\mathbf W_1\boldsymbol x)^T,\qquad
\frac{\partial L}{\partial\mathbf W_2} = \mathbf W_3^T\boldsymbol e\,(\mathbf W_1\boldsymbol x)^T,\qquad
\frac{\partial L}{\partial\mathbf W_1} = \mathbf W_2^T\mathbf W_3^T\boldsymbol e\,\boldsymbol x^T .
\]

Every gradient is (error sent backwards) times (input of the layer)\(^T\) -- the rule
\(\Delta w_{ij}^{(l)} = \eta\,\delta_j^{(l)}y_i^{(l-1)}\) for a whole layer at once. The backward factor
\(\mathbf W_3^T\boldsymbol e\) is computed once and reused; and the deeper the layer, the more matrices (and, with
activations, factors \(f'\)) multiply the error.

*Slides: Linear Network in Matrix Notation, Gradients Are Products*

## Gradients by wiggling? {#finite-differences}

Why not *measure* the derivative? The forward difference
\(\partial\varepsilon/\partial w \approx (\varepsilon(w+h) - \varepsilon(w))/h\) has two error sources: for large \(h\) the
curve is not a line (truncation error \(\propto h\)), for tiny \(h\) rounding errors of size \(10^{-16}/h\) take over. At best
it is accurate to about \(10^{-9}\), at \(h\approx 10^{-8}\), the square root of the machine precision. And it is expensive:
\(N\) weights need \(N+1\) forward passes, while backpropagation (reverse-mode automatic differentiation) gives all \(N\)
derivatives for about three passes, because each \(\delta_j^{(l)}\) is computed once and reused by all weights into unit
\(j\).

<div class="pr-demo" data-demo="10_mlp/finite-diff"></div>

**Try this:**

1. Reproduce the slide: for \(w_{11}^{(1)}\) the error is \(5\cdot 10^{-4}\) at \(h = 0.1\), best (\(6\cdot 10^{-10}\)) at
   \(h = 10^{-8}\), and \(2.5\cdot 10^{-2}\) at \(h = 10^{-15}\).
2. Switch to the central difference: the truncation error falls like \(h^2\), so the best \(h\) is larger -- at the price of
   \(2N\) passes.
3. Pick \(w_{22}^{(1)}\): it multiplies \(x_2 = 0\), so both derivatives are exactly zero. Finite differences remain useful to
   *check* a backpropagation implementation, not to train.

*Slides: Geek Breaks "Gradients by wiggling? (1/2) Finite differences", "(2/2) Backpropagation is cheap"*

## Check your understanding

??? question "Why can a single perceptron not learn XOR, but an MLP with two hidden units can?"
    A perceptron draws one line, and no line separates \(\{(0,0),(1,1)\}\) from \(\{(1,0),(0,1)\}\). The two hidden units
    (OR and AND) map the inputs to a hidden space where both orange samples land on \((1,0)\); there one line separates the
    classes.

??? question "What happens to an MLP if all activation functions are linear?"
    Every layer is a matrix multiplication, and the product \(\mathbf W_L\cdots\mathbf W_1\) is again one matrix: the network
    is a single linear map, no matter how deep. It cannot solve XOR.

??? question "Why can the step function not be trained by backpropagation?"
    Every sensitivity contains the factor \(f'(\text{net})\). For the step function \(f' = 0\) everywhere except at the jump,
    where it is not defined, so all gradients vanish and no weight moves.

??? question "Write down the backpropagation recursion and the update rule."
    \(\delta_k^{(L)} = (t_k - y_k^{(L)})f'(\text{net}_k^{(L)})\) at the output,
    \(\delta_j^{(l)} = f'(\text{net}_j^{(l)})\sum_k w_{jk}^{(l+1)}\delta_k^{(l+1)}\) for hidden layers, and
    \(\Delta w_{ij}^{(l)} = \eta\,\delta_j^{(l)}y_i^{(l-1)}\) for every weight.

??? question "Why do the first layers of a deep sigmoid network learn so slowly?"
    The sensitivity of layer 1 is the output sensitivity times a product of one factor \(f'\,w\) per layer. With
    \(f'\le\frac14\) and moderate weights each factor is below 1, so the product shrinks geometrically -- about
    \(10^{-12}\) after 20 layers.

??? question "Why is backpropagation preferred over finite differences?"
    It is exact up to rounding, while finite differences have truncation and rounding errors. And it is cheap: about three
    forward passes for all \(N\) derivatives instead of \(N+1\) passes.
