r"""
Use this module to write your answers to the questions in the notebook.

Note: Inside the answer strings you can use Markdown format and also LaTeX
math (delimited with $$).
"""

# ==============
# Part 1 (Backprop) answers

part1_q1 = r"""
**Your answer:**

Here $\mathbf{X}\in\mathbb{R}^{64\times 1024}$, $\mathbf{W}\in\mathbb{R}^{512\times 1024}$, $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top+\mathbf{b}\in\mathbb{R}^{64\times 512}$.

**1.A** The Jacobian $\frac{\partial \mathbf{Y}}{\partial \mathbf{X}}$ has one entry $\frac{\partial Y_{n,j}}{\partial X_{m,k}}$ for every pair of output and input elements, so its shape is
$(64, 512, 64, 1024)$, i.e. $N\times D_{out}\times N\times D_{in}$.

**1.B** As a $64\times 64$ block matrix, block $(n,m)$ is $\frac{\partial \mathbf{y}_n}{\partial \mathbf{x}_m}\in\mathbb{R}^{512\times 1024}$.
Since $\mathbf{y}_n = \mathbf{W}\mathbf{x}_n + \mathbf{b}$ depends only on sample $n$:
$$
\frac{\partial \mathbf{y}_n}{\partial \mathbf{x}_m} = \begin{cases}\mathbf{W} & n=m\\ \mathbf{0} & n\neq m\end{cases}
$$
So the Jacobian is **block diagonal**, and all 64 diagonal blocks are the **same** matrix $\mathbf{W}$. Samples in the batch do not affect each other's outputs.

**1.C** Yes. Since every off-diagonal block is zero and every diagonal block is $\mathbf{W}$, all the information is in $\mathbf{W}$ itself.
We do not need to store the $64\cdot512\cdot64\cdot1024 \approx 2.1\cdot10^9$ entries; we can store a single block of shape $(512, 1024)$ (which is just $\mathbf{W}$, already in memory).

**1.D** By the chain rule, for one element:
$$
\frac{\partial L}{\partial X_{n,k}} = \sum_{m,j}\frac{\partial L}{\partial Y_{m,j}}\frac{\partial Y_{m,j}}{\partial X_{n,k}}
= \sum_{j}\frac{\partial L}{\partial Y_{n,j}} W_{j,k},
$$
because $Y_{m,j}=\sum_k X_{m,k}W_{j,k}+b_j$ depends on $X_{n,k}$ only when $m=n$. In matrix form:
$$
\delta\mathbf{X} = \delta\mathbf{Y}\,\mathbf{W}\quad\in\mathbb{R}^{64\times 1024},
$$
a $(64\times512)\cdot(512\times1024)$ product. No Jacobian is ever built.

**1.E** $\frac{\partial \mathbf{Y}}{\partial \mathbf{W}}$ has one entry $\frac{\partial Y_{n,j}}{\partial W_{p,k}}$ per output element and weight element, so its shape is
$(64, 512, 512, 1024)$, i.e. $N\times D_{out}\times D_{out}\times D_{in}$.
As a block matrix indexed by the output element $(n,j)$, each block is $\frac{\partial Y_{n,j}}{\partial \mathbf{W}}$ and has the shape of $\mathbf{W}$, $(512\times 1024)$.
Each such block is very sparse: $\frac{\partial Y_{n,j}}{\partial W_{p,k}} = \mathbb{1}[p=j]\,X_{n,k}$, so only row $j$ is non-zero and it equals $\mathbf{x}_n$.
This again lets us compute $\delta\mathbf{W}=\mathbf{\delta\mathbf{Y}}^\top\mathbf{X}$ directly.
"""

part1_q2 = r"""
**Your answer:**

Yes, second-order information can help, although it is rarely used directly for deep networks.

Gradient descent uses a first-order (linear) model of the loss, so it does not know how fast the gradient changes.
The Hessian $\mathbf{H}=\nabla^2 L$ describes the curvature. Using the second-order Taylor expansion
$L(\mathbf{theta+\Delta)\approx L(\mathbf{theta)+\mathbf{g}^\top\Delta+\tfrac12\Delta^\top\mathbf{H}\Delta$ and minimizing over $\Delta$ gives **Newton's method**:
$$
\mathbf{theta \leftarrow \mathbf{theta - \mathbf{H}^{-1}\,\nabla L(\mathbf{theta).
$$

Scenarios where it helps:
- **Ill-conditioned problems.** When the loss is a long narrow valley (very different curvature in different directions), GD must use a small learning rate to stay stable in the steep direction, so it crawls along the flat direction and zig-zags. Multiplying by $\mathbf{H}^{-1}$ rescales every direction by its own curvature, so the step is large where the loss is flat and small where it is steep. On a quadratic loss Newton's method converges in one step.
- **Choosing the step size.** Even without inverting $\mathbf{H}$, the curvature along the gradient ($\mathbf{g}^\top\mathbf{H}\mathbf{g}$) gives the optimal learning rate for a step in that direction.
- **Saddle points.** The sign of the Hessian's eigenvalues tells us whether a point with $\nabla L\approx 0$ is a minimum or a saddle, and the negative-curvature eigenvectors give a direction to escape it.

The limitation is cost: with $P$ parameters the Hessian has $P^2$ entries and inverting it costs $O(P^3)$, which is impossible for networks with millions of parameters. Also, plain Newton is attracted to saddle points in non-convex problems.
That is why in practice we use cheap approximations of second-order information: quasi-Newton methods (L-BFGS), Hessian-vector products (Hessian-free optimization), or diagonal per-parameter scaling such as RMSProp and Adam.
"""


# ==============
# Part 2 (Optimization) answers


def part2_overfit_hp():
    wstd, lr, reg = 0, 0, 0
    # TODO: Tweak the hyperparameters until you overfit the small dataset.
    # ====== YOUR CODE: ======
    wstd, lr, reg = 0.1, 0.05, 0.0
    # ========================
    return dict(wstd=wstd, lr=lr, reg=reg)


def part2_optim_hp():
    wstd, lr_vanilla, lr_momentum, lr_rmsprop, reg, = (
        0,
        0,
        0,
        0,
        0,
    )

    # TODO: Tweak the hyperparameters to get the best results you can.
    # You may want to use different learning rates for each optimizer.
    # ====== YOUR CODE: ======
    wstd = 0.1
    lr_vanilla = 0.02
    lr_momentum = 0.005
    lr_rmsprop = 3e-4
    reg = 1e-3
    # ========================
    return dict(
        wstd=wstd,
        lr_vanilla=lr_vanilla,
        lr_momentum=lr_momentum,
        lr_rmsprop=lr_rmsprop,
        reg=reg,
    )


def part2_dropout_hp():
    wstd, lr, = (
        0,
        0,
    )
    # TODO: Tweak the hyperparameters to get the model to overfit without
    # dropout.
    # ====== YOUR CODE: ======
    wstd, lr = 0.1, 0.003
    # ========================
    return dict(wstd=wstd, lr=lr)


part2_q1 = r"""
**Your answer:**

**1. No dropout vs. dropout.** Yes, the graphs match what we expected.

We tuned the hyperparameters so that the model without dropout overfits the small training set (400 images), and it does:
- With `dropout=0` the training accuracy rises quickly to about 98% and the training loss drops to about 0.2.
- At the same time the test accuracy stays around 21-26% and does not improve, and the test loss grows from about 2.3 to about 3.4.

So the model memorizes the training images instead of learning features that generalize, and becomes more and more confidently wrong on the test set.

With `dropout=0.4` the training curves rise more slowly (training accuracy about 69% after 30 epochs, training loss about 0.9), but the gap between train and test is much smaller.
The test loss stays lower than without dropout (about 2.1-2.4 instead of up to 3.4), and the test accuracy ends higher (about 28% vs. about 23%).
This is what dropout should do: each training step uses a random sub-network, so neurons cannot co-adapt to memorize specific samples, and the model behaves like an average of many thinned networks. This acts as regularization, at the cost of slower fitting of the training set.

**2. Low dropout (0.4) vs. high dropout (0.8).**
With `dropout=0.8` only 20% of the hidden activations survive each step. The training signal is so noisy and the effective model so small that the network **underfits**: training accuracy stays around 18-19% and training loss stays around 2.2, close to the 2.3 of random guessing for 10 classes. The test accuracy (about 15-17%) is also the lowest of the three.
So there is a trade-off. Too little dropout (0) overfits, too much (0.8) prevents the model from learning at all, and a moderate value (0.4) gives the best generalization in our runs.
"""

part2_q2 = r"""
**Your answer:**

Yes, it is possible.

Accuracy only depends on whether the arg-max class is correct, while the cross-entropy loss depends on the probability given to the correct class, $-\log \hat{y}_{y}$, for **every** sample.
The two can move in opposite directions.

During an epoch the model can become much more confident on samples it already gets right, or much less wrong on samples it gets very wrong.
This lowers the loss a lot. At the same time, a few samples that were correct by a small margin can flip to a wrong class by a small margin. Each flip lowers the accuracy but raises the loss only a little.

Example with 3 test samples whose correct-class probabilities go from epoch $t$ to $t+1$ as follows (in sample 3 at epoch $t+1$, some other class gets probability 0.61, so it is now misclassified):
- Sample 1: $0.51 \rightarrow 0.95$ (correct both times), loss $0.67\rightarrow0.05$.
- Sample 2: $0.05 \rightarrow 0.30$ (wrong both times), loss $3.00\rightarrow1.20$.
- Sample 3: $0.51 \rightarrow 0.39$ (flips from correct to wrong), loss $0.67\rightarrow0.94$.

The mean loss goes from $1.45$ to $0.73$, while the accuracy drops from $2/3$ to $1/3$.
"""

part2_q3 = r"""
**Your answer:**

**1. GD vs. SGD.**

Similarities:
- Both are first-order methods with the same update rule $\mathbf{theta\leftarrow\mathbf{theta-\eta\mathbf{g}$ and the same hyperparameters (learning rate, regularization, optional momentum).
- The mini-batch gradient used by SGD is an **unbiased** estimate of the full gradient used by GD: $\mathbb{E}[\mathbf{g_{SGD}] = \nabla L(\mathbf{theta)$. So on average both move in the same direction.

Differences:
- **Gradient:** GD uses the exact gradient over the whole training set. SGD uses one sample or a mini-batch, so its gradient is noisy, with variance that shrinks as the batch grows.
- **Cost per step and memory:** a GD step needs a forward and backward pass over all $N$ samples, which needs a lot of compute and memory. An SGD step costs only $B\ll N$ samples.
- **Updates per epoch:** GD makes one update per epoch, SGD makes $N/B$. SGD usually reduces the loss much faster in wall-clock time, especially when the data is redundant.
- **Convergence:** GD is deterministic and its loss decreases smoothly. With a suitable fixed learning rate it converges to a stationary point. SGD's loss is noisy; to converge exactly it needs a decaying learning rate, otherwise it oscillates around the minimum.
- **Exploration and generalization:** the noise in SGD helps it escape saddle points and sharp minima. It tends to find flatter minima, which often generalize better. GD can get stuck in these places.
- **Online data:** SGD can work with streaming data or datasets that do not fit in memory, while GD needs the whole dataset for each step.

**2. Momentum with GD.**
Yes, momentum is useful with GD too. Its main benefit is not averaging out noise, which GD does not have. It helps with **ill-conditioning**: in a narrow valley the gradient points mostly across the valley, so plain GD zig-zags and makes slow progress along it.
Momentum accumulates the consistent component of the gradient (along the valley) and cancels the oscillating component (across it), which speeds up convergence a lot. This is the classic heavy-ball / Nesterov acceleration, which was analyzed for full-batch GD in the first place.
Since each GD step is expensive, reducing the number of steps is especially valuable. The cost is one extra buffer the size of the parameters.

**3.1 Is the gradient equivalent to GD?**
Yes, as long as the losses are weighted correctly. Split the $N$ samples into disjoint batches $B_1,\dots,B_K$. The GD loss is
$$
L(\mathbf{theta)=\frac1N\sum_{i=1}^N \ell_i(\mathbf{theta)=\sum_{k=1}^K \frac{1}{N}\sum_{i\in B_k}\ell_i(\mathbf{theta) = \sum_{k=1}^K \frac{|B_k|}{N} L_{B_k}(\mathbf{theta),
$$
where $L_{B_k}$ is the mean loss of batch $k$. The gradient is linear, so
$$
\nabla L = \sum_{k=1}^K \frac{|B_k|}{N}\nabla L_{B_k},
$$
which is exactly what one backward pass on the weighted sum of the batch losses computes. If we just add the batch **means** without the weights $|B_k|/N$, we get the same direction scaled by $K$ (for equal batch sizes), which is the same as GD with a $K$ times larger learning rate.
The parameters do not change between the forward passes, so every batch is evaluated at the same $\mathbf{theta$, as in GD. (This assumes the model has no batch-dependent layers such as batch-norm and no randomness such as dropout; otherwise the result is not exactly the same as one pass over the full batch.)

**3.2 Why the out-of-memory error?**
To call `backward()` on the summed loss, autograd must keep the **computation graph of every batch**, including all the intermediate activations saved for the backward pass, until the single backward pass at the end.
These activations, not the input batch, take most of the memory, and they grow linearly with the number of batches processed. After enough batches the stored activations are about as large as for a forward pass over the whole dataset, which is exactly what did not fit in memory.

**3.3 How to fix it.**
Use **gradient accumulation**: call `backward()` after **each** batch on its weighted loss $\frac{|B_k|}{N}L_{B_k}$, without calling `optimizer.step()` and without zeroing the gradients in between. PyTorch adds the gradients into `.grad`, and each batch's graph is freed right after its backward pass, so only one batch's activations are in memory at a time.
After the last batch, `.grad` holds exactly the full GD gradient from 3.1. Then call `optimizer.step()` once and `optimizer.zero_grad()`.
(If the losses are kept for logging, store `loss.item()` or a detached tensor, not the loss tensor itself, otherwise the graphs stay alive.)
"""


# ==============


# ==============
# Part 3 (MLP) answers


def part3_arch_hp():
    n_layers = 0  # number of layers (not including output)
    hidden_dims = 0  # number of output dimensions for each hidden layer
    activation = "none"  # activation function to apply after each hidden layer
    out_activation = "none"  # activation function to apply at the output layer
    # TODO: Tweak the MLP architecture hyperparameters.
    # ====== YOUR CODE: ======
    n_layers = 3
    hidden_dims = 32
    activation = "relu"
    out_activation = "none"
    # ========================
    return dict(
        n_layers=n_layers,
        hidden_dims=hidden_dims,
        activation=activation,
        out_activation=out_activation,
    )


def part3_optim_hp():
    import torch.nn
    import torch.nn.functional

    loss_fn = None  # One of the torch.nn losses
    lr, weight_decay, momentum = 0, 0, 0  # Arguments for SGD optimizer
    # TODO:
    #  - Tweak the Optimizer hyperparameters.
    #  - Choose the appropriate loss function for your architecture.
    #    What you returns needs to be a callable, so either an instance of one of the
    #    Loss classes in torch.nn or one of the loss functions from torch.nn.functional.
    # ====== YOUR CODE: ======
    loss_fn = torch.nn.CrossEntropyLoss()
    lr = 0.01
    weight_decay = 1e-4
    momentum = 0.9
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part3_q1 = r"""
**Your answer:**

**1.**
1. **Optimization error:** the optimizer did not find the best model in the class on the training data ($L_S(\hat h) - \min_{h\in\mathcal H} L_S(h)$), e.g. too few epochs or a bad learning rate.
2. **Generalization error:** the gap between the training data and unseen data ($L_\mathcal{D}(\hat h) - L_S(\hat h)$), caused by overfitting or by a training set that does not represent the test distribution.
3. **Approximation error:** even the best model in the class is worse than the best possible predictor, because the class (architecture) is too limited.

**2.**
- **Optimization: low.** Training loss is flat at $\approx 0.15$ and training accuracy at $\approx 94\%$ after a few epochs. The rest is noise where the moons overlap.
- **Generalization: high.** Validation accuracy is 5–10 points below training ($85.9\%$ vs. $93.7\%$) and the validation loss jumps around. Looking at the data plots, the validation moons are tilted differently from most of the training moons, because the data was split without shuffling. The model learned a boundary that fits the training data well, but on the validation set many class-1 points fall just on the wrong side of it, and each small shift of the boundary between epochs changes the validation results a lot. This is the error we would try to reduce (better-mixed data, regularization, threshold selection).
- **Approximation: low.** The decision boundary follows the shape of the moons, the remaining errors are in the overlap region.

"""

part3_q2 = r"""
**Your answer:**

**Low FPR at the cost of higher FNR: spam filter** (positive = spam). A false positive hides a real email, which is costly, a false negative is just one spam in the inbox.

**Low FNR at the cost of higher FPR: screening for a dangerous, treatable disease** (positive = sick). A false negative leaves a sick patient untreated; a false positive only leads to an extra, more accurate test.

We move along this trade-off with the threshold: raising it lowers FPR and raises FNR.

"""

part3_q3 = r"""
**Your answer:**

Test accuracies were all between $88.8\%$ and $90.2\%$. The problem is 2-D and simple, so accuracy is limited by noise and the train/test shift, not by model size. (We used tanh: with ReLU, width-2 models with depth 2 or 4 got stuck at $50\%$ because their units died.)

1. **Fixed depth, varying width:** width 2 gives a coarse boundary made of a few straight segments with sharp corners (depth 1 slightly underfits: $90.5\%$ train accuracy). Width 8 and 32 give a smooth S-curve between the moons. Test accuracy barely changes, except at depth 4, where width 2 is a bottleneck that is harder to train ($88.8 \to 89.8 \to 90.1$).
2. **Fixed width, varying depth:** more layers give a more curved boundary that hugs the moon tips. At width 2, training accuracy rises ($90.5 \to 93.2$) but test accuracy falls slightly ($90.2 \to 88.8$): the deeper model fits the training distribution more tightly. Depth-4 models had the lowest validation accuracy at threshold 0.5 and the most extreme thresholds ($0.05$–$0.24$), so they were the least well calibrated.
3. **`depth=1, width=32` vs. `depth=4, width=8`** (162 vs. 258 parameters by our count, so similar but not equal): test accuracy is almost the same ($90.2$ vs. $89.8$), and both learned a similar S-curve. The deep model reached only $85.4\%$ validation accuracy at 0.5 and needed a threshold of $0.05$; the shallow one reached $91.7\%$ with $0.36$. Depth adds expressiveness this problem does not need and makes the model harder to train and calibrate, so the shallow, wide model is the better use of parameters here.
4. **Threshold selection:** yes, it helped in 7 of the 9 models (average test accuracy went from $88.5\%$ to $89.8\%$, and up to $+4$ points for the deepest models). The threshold is how sure the model must be before it says "1". Because the test data looks a bit different from the training data, at threshold 0.5 the models were too hesitant to say "1": they missed many real class-1 points and made few false alarms. The validation data looks more like the test data, so choosing the threshold on it lowered the threshold (all chosen values were below 0.5). The models then said "1" more easily, fixing many more misses than the false alarms they added. It does not always help, because the ROC method balances misses and false alarms rather than maximizing accuracy. One model (depth 1, width 2) was already balanced at 0.5, so moving the threshold slightly lowered its accuracy ($91.0\% \to 90.2\%$).

"""

# ==============
# Part 4 (CNN) answers


def part4_optim_hp():
    import torch.nn
    import torch.nn.functional

    loss_fn = None  # One of the torch.nn losses
    lr, weight_decay, momentum = 0, 0, 0  # Arguments for SGD optimizer
    # TODO:
    #  - Tweak the Optimizer hyperparameters.
    #  - Choose the appropriate loss function for your architecture.
    #    What you returns needs to be a callable, so either an instance of one of the
    #    Loss classes in torch.nn or one of the loss functions from torch.nn.functional.
    # ====== YOUR CODE: ======
    loss_fn = torch.nn.CrossEntropyLoss()  # CNN outputs raw class scores
    lr = 0.005
    weight_decay = 0.0 
    momentum = 0.9
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part4_q1 = r"""
**Your answer:**

The regular block applies two $3\times3$ convolutions $256\rightarrow256$. The bottleneck block applies $1\times1$ $256\rightarrow64$, then $3\times3$ $64\rightarrow64$, then $1\times1$ $64\rightarrow256$.
A conv layer with kernel $k\times k$, $C_{in}$ input and $C_{out}$ output channels has $k^2 C_{in} C_{out}$ weights plus $C_{out}$ biases.

**1. Number of parameters.** A conv layer with $C_{in}$ input channels, $C_{out}$ output channels and a $k\times k$ kernel has $k^2 C_{in} C_{out} + C_{out}$ parameters (weights + biases).

- **Regular block** (two $3\times3$ convs, $256\to256\to256$):
  $2\cdot(3^2\cdot256\cdot256 + 256) = 2\cdot590{,}080 = \mathbf{1{,}180{,}160}$
- **Bottleneck block** ($1\times1$: $256\to64$, $3\times3$: $64\to64$, $1\times1$: $64\to256$):
  $(1^2\cdot256\cdot64+64) + (3^2\cdot64\cdot64+64) + (1^2\cdot64\cdot256+256) = 16{,}448 + 36{,}928 + 16{,}640 = \mathbf{70{,}016}$

The bottleneck block has about $17\times$ fewer parameters.

**2. Number of FLOPs.** For each output pixel, a conv does about one multiply-add per weight, so the cost of a layer is roughly $2\cdot(\text{weights})\cdot H\cdot W$. All convs here keep $H\times W$ the same, so the FLOPs scale with the parameter counts: the bottleneck block needs roughly $17\times$ fewer operations. The saving comes from running the expensive $3\times3$ conv on 64 channels instead of 256, while the $1\times1$ convs are cheap.

**3. Ability to combine the input.**
1. **Spatially (within feature maps):** the regular block has two $3\times3$ convs, so each output pixel depends on a $5\times5$ neighbourhood of the input. The bottleneck block has only one $3\times3$ conv (the $1\times1$ convs see a single pixel), so its receptive field is only $3\times3$. The regular block combines the input spatially more.
2. **Across feature maps:** every conv combines all of its input channels, so both blocks mix across feature maps. The regular block does it at full width (256 channels) in both layers. The bottleneck block has the $1\times1$ convs dedicated to mixing channels, but it first compresses 256 channels into 64, so the $3\times3$ conv works on a reduced summary of the input. The regular block therefore combines more information across feature maps, at a much higher cost.

"""


part4_q2 = r"""
**Your answer:**

**1.** $\mathbf{y}_1 = \mathbf{M}\mathbf{x}_1$, so $y_{1,i}=\sum_j M_{i,j}x_{1,j}$ and $\frac{\partial y_{1,i}}{\partial x_{1,j}} = M_{i,j}$. By the chain rule
$$
\frac{\partial L}{\partial x_{1,j}} = \sum_i \frac{\partial L}{\partial y_{1,i}} M_{i,j}
\quad\Longrightarrow\quad
\frac{\partial L}{\partial \mathbf{x}_1} = \mathbf{M}^\top\frac{\partial L}{\partial \mathbf{y}_1}.
$$

**1.** $y_1 = M x_1$, so $\frac{\partial y_1}{\partial x_1} = M$ and by the chain rule:
$$\frac{\partial L}{\partial x_1} = M^\top \frac{\partial L}{\partial y_1}$$

**2.** $y_2 = x_2 + M x_2 = (I + M)x_2$ (here $M$ must be square, $m=n$, for the sum to be defined), so $\frac{\partial y_2}{\partial x_2} = I + M$ and:
$$\frac{\partial L}{\partial x_2} = (I + M)^\top \frac{\partial L}{\partial y_2} = \frac{\partial L}{\partial y_2} + M^\top \frac{\partial L}{\partial y_2}$$

**3.** Stack $k$ such layers and backpropagate from the output $y$ to the input $x$:

- **Without skips:** $\frac{\partial L}{\partial x} = M_1^\top M_2^\top \cdots M_k^\top \frac{\partial L}{\partial y}$. Each multiplication by a matrix with small entries typically shrinks the gradient, so after $k$ layers it shrinks roughly exponentially in $k$. The gradient reaching the first layers is close to zero, so those layers barely learn: the gradient vanishes.
- **With skips:** $\frac{\partial L}{\partial x} = (I+M_1)^\top \cdots (I+M_k)^\top \frac{\partial L}{\partial y}$. Expanding the product gives $\frac{\partial L}{\partial y}$ itself, plus terms with one $M_i^\top$, plus terms with two, and so on. The first term is the gradient passed back unchanged through the identity (skip) paths, so even if every $M_i$ is tiny, the gradient at the input stays about as large as at the output. Each layer therefore receives a useful gradient no matter how deep the network is, and the small $M$ terms only add corrections to it.

"""

# ==============

# ==============
# Part 5 (CNN Experiments, Optional) answers


part5_q1 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""

part5_q2 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""

part5_q3 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""

part5_q4 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""


# ==============
