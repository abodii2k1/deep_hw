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
    raise NotImplementedError()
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
    raise NotImplementedError()
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part3_q1 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""

part3_q2 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

"""

part3_q3 = r"""
**Your answer:**


Write your answer using **markdown** and $\LaTeX$:
```python
# A code block
a = 2
```
An equation: $e^{i\pi} -1 = 0$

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
    raise NotImplementedError()
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part4_q1 = r"""
**Your answer:**

The regular block applies two $3\times3$ convolutions $256\rightarrow256$. The bottleneck block applies $1\times1$ $256\rightarrow64$, then $3\times3$ $64\rightarrow64$, then $1\times1$ $64\rightarrow256$.
A conv layer with kernel $k\times k$, $C_{in}$ input and $C_{out}$ output channels has $k^2 C_{in} C_{out}$ weights plus $C_{out}$ biases.

**1. Number of parameters.**

Regular block:
$$
2\cdot\left(3\cdot3\cdot256\cdot256 + 256\right) = 2\cdot(589{,}824+256) = 1{,}180{,}160.
$$

Bottleneck block:
$$
\begin{align}
1\times1,\ 256\rightarrow64&: \ 1\cdot1\cdot256\cdot64+64 = 16{,}448\\
3\times3,\ 64\rightarrow64&: \ 3\cdot3\cdot64\cdot64+64 = 36{,}928\\
1\times1,\ 64\rightarrow256&: \ 1\cdot1\cdot64\cdot256+256 = 16{,}640\\
\text{total}&: \ 70{,}016
\end{align}
$$

So the bottleneck block has about **17 times fewer** parameters (the shortcut is the identity in both cases and has no parameters).

**2. Floating point operations.**
For a convolution with stride 1 and "same" padding, each weight is used once per output pixel. So the number of multiply-adds is about (number of weights) $\times\ H\times W$.
For an $H\times W$ feature map the regular block needs about $1.18\cdot10^6\cdot HW$ multiply-adds and the bottleneck about $7\cdot10^4\cdot HW$. That is, the bottleneck needs about **17 times fewer** FLOPs, the same ratio as for the parameters.
Most of the saving comes from running the expensive $3\times3$ convolution on 64 channels instead of 256. The residual addition costs only $256\cdot HW$ additions in both blocks, which is negligible.

**3. Ability to combine the input.**
1. **Spatially (within feature maps):** the regular block has two $3\times3$ convolutions, so each output pixel sees a $5\times5$ neighborhood of the input. The bottleneck block has only one $3\times3$ convolution ($1\times1$ convolutions do not mix pixels), so its receptive field is only $3\times3$. The regular block combines spatial information more.
2. **Across feature maps:** both blocks mix all channels in every convolution. The bottleneck does it very cheaply with the $1\times1$ convolutions, which are fully-connected layers across channels at every pixel. However, it first projects the 256 channels down to 64. All the spatial processing happens in this compressed 64-dimensional space, so the block's channel mixing is limited to a low-rank (at most rank 64) transform plus the identity shortcut. The regular block can learn an arbitrary full-rank $256\rightarrow256$ mixing in both convolutions, at a much higher cost.
"""


part4_q2 = r"""
**Your answer:**

**1.** $\mathbf{y}_1 = \mathbf{M}\mathbf{x}_1$, so $y_{1,i}=\sum_j M_{i,j}x_{1,j}$ and $\frac{\partial y_{1,i}}{\partial x_{1,j}} = M_{i,j}$. By the chain rule
$$
\frac{\partial L}{\partial x_{1,j}} = \sum_i \frac{\partial L}{\partial y_{1,i}} M_{i,j}
\quad\Longrightarrow\quad
\frac{\partial L}{\partial \mathbf{x}_1} = \mathbf{M}^\top\frac{\partial L}{\partial \mathbf{y}_1}.
$$

**2.** $\mathbf{y}_2 = \mathbf{x}_2 + \mathbf{M}\mathbf{x}_2 = (\mathbf{I}+\mathbf{M})\mathbf{x}_2$ (here $m=n$ so the sum is defined), so $\frac{\partial y_{2,i}}{\partial x_{2,j}} = \delta_{i,j} + M_{i,j}$ and
$$
\frac{\partial L}{\partial \mathbf{x}_2} = (\mathbf{I}+\mathbf{M})^\top\frac{\partial L}{\partial \mathbf{y}_2} = \frac{\partial L}{\partial \mathbf{y}_2} + \mathbf{M}^\top\frac{\partial L}{\partial \mathbf{y}_2}.
$$

**3.** Consider $k$ such layers in a row, each with its own matrix $\mathbf{M}_l$, and write $\mathbf{g}=\frac{\partial L}{\partial \mathbf{y}}$ for the gradient at the output.

Without skip connections, applying 1. $k$ times gives
$$
\frac{\partial L}{\partial \mathbf{x}} = \mathbf{M_1}^\top\mathbf{M_2}^\top\cdots\mathbf{M_k}^\top\,\mathbf{g},
\qquad
\left\lVert \frac{\partial L}{\partial \mathbf{x}}\right\rVert \le \prod_{l=1}^k\left\lVert \mathbf{M}_l\right\rVert\,\left\lVert \mathbf{g}\right\rVert.
$$
With small entries (e.g. Xavier initialization) the norm of each $\mathbf{M}_l$ is typically below 1. The product of $k$ such factors then shrinks **exponentially** with depth, so the early layers receive almost no gradient: the gradient vanishes.

With skip connections, applying 2. $k$ times gives
$$
\frac{\partial L}{\partial \mathbf{x}} = (\mathbf{I}+\mathbf{M_1}^\top)\cdots(\mathbf{I}+\mathbf{M_k}^\top)\,\mathbf{g}
= \mathbf{g} + \sum_{l}\mathbf{M_l}^\top\mathbf{g} + \sum_{l<l'}\mathbf{M_l}^\top\mathbf{M_{l'}}^\top\mathbf{g} + \dots + \mathbf{M_1}^\top\cdots\mathbf{M_k}^\top\mathbf{g}.
$$
Expanding the product always gives the **identity term $\mathbf{g}$ itself**, plus terms that pass through only some of the layers.
The identity path carries the output gradient back to any earlier layer unchanged, no matter how deep the network is, so the small entries of $\mathbf{M}$ cannot make it vanish. Only the term that goes through all $k$ layers is the vanishing product from the non-residual case, and it is just one of $2^k$ terms.
In other words, each residual layer has Jacobian $\mathbf{I}+\mathbf{M}$, whose singular values are close to 1 when $\mathbf{M}$ is small. Multiplying many of them neither shrinks nor explodes the gradient, which is why very deep residual networks can be trained.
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
