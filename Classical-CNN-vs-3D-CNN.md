# Classical CNN vs 3D CNN

## Overview

Convolutional Neural Networks were originally designed for 2D grid-structured data — images with height, width, and color channels. Extending deep learning to 3D geometry requires rethinking the input representation, the convolution operation, and how spatial structure is captured. This page contrasts classical 2D CNNs with the major 3D deep learning approaches.

![CNN filter sliding over an image](https://upload.wikimedia.org/wikipedia/commons/9/90/CNN-filter-animation-1.gif)
*A 2D convolutional filter sliding over an image — the fundamental operation of classical CNNs.*

---

## Input Representation

| Aspect | Classical 2D CNN | 3D Deep Learning |
|--------|-----------------|-----------------|
| **Data format** | Regular pixel grid (H × W × C) | Point cloud, voxel grid, mesh, or implicit surface |
| **Spatial structure** | Implicit in grid position | Must be explicitly handled (unordered, irregular) |
| **Sensor source** | RGB camera | LiDAR, structured-light, photogrammetry, depth camera |
| **Memory (typical)** | 224×224×3 ≈ 150 KB | 1024 points × 3 coords ≈ 12 KB (PointNet) |
| **Resolution scaling** | O(H × W) | O(N) points or O(N³) for voxels |

---

## Architectural Comparison

### 2D CNN (e.g., ResNet, VGG)

The core operation: a learned kernel convolves across the 2D spatial dimensions, detecting local patterns regardless of position (translation equivariance).

![2D convolution kernel sliding over input](https://upload.wikimedia.org/wikipedia/commons/1/19/2D_Convolution_Animation.gif)
*2D image-kernel convolution — the kernel slides across the input producing a feature map.*

![CNN processing a color image](https://upload.wikimedia.org/wikipedia/commons/9/95/Convolutional_Neural_Network_with_Color_Image_Filter.gif)
*A CNN filter processing RGB channels — convolution applies independently per channel then sums.*

```
Input image (H×W×C)
    → Conv2D + BN + ReLU   (local spatial filters)
    → MaxPool2D            (spatial downsampling)
    → ... repeated blocks
    → Global Average Pool
    → FC → Softmax
```

Key properties:
- Convolution exploits **translation equivariance** on a regular grid
- Receptive field grows with depth via pooling
- Padding and stride control the output spatial size

![Effect of padding and stride on convolution output](https://upload.wikimedia.org/wikipedia/commons/0/04/Convolution_arithmetic_-_Padding_strides.gif)
*Padding (blue border) and stride control output resolution — a critical design choice in CNN architecture.*

### 3D CNN Approaches

#### 1. Voxel-based (VoxNet, 3D-ShapeNets)

```
Input: 3D occupancy grid (D×H×W)
    → Conv3D + BN + ReLU
    → MaxPool3D
    → FC → output
```

- Directly extends 2D CNN to volumetric data
- **Problem:** memory grows as O(N³) — a 128³ grid = 2M voxels
- Sparse voxel methods (SparseConvNet, MinkowskiEngine) address this

#### 2. Point-based (PointNet, PointNet++)

```
Input: unordered point set {p₁, ..., pₙ} ∈ ℝ³
    → Per-point MLP (shared weights)
    → Symmetric aggregation (max-pool)
    → Global feature vector
    → FC → output
```

- No grid required — processes raw point clouds directly
- **Permutation invariant** by design (max-pool is order-agnostic)
- PointNet++ adds hierarchical local grouping for fine-grained features

#### 3. Graph-based (DGCNN, PointGNN)

```
Input: point cloud
    → Build k-NN graph dynamically
    → Edge convolutions on local neighborhoods
    → Graph pooling → global feature
```

- Captures local topology that PointNet misses
- Edge features encode relative geometry between neighboring points

#### 4. Attention-based (Point Transformer)

Modern 3D architectures apply self-attention directly to point neighborhoods — borrowing the mechanism from Transformers.

![Self-attention mechanism animation](https://upload.wikimedia.org/wikipedia/commons/0/05/Attention-animated.gif)
*Attention mechanism: each element attends to all others weighted by relevance — applied to 3D point neighborhoods in Point Transformer.*

#### 5. Projection-based (Multi-View CNN, RangeNet)

```
Input: point cloud
    → Project to 2D views (front, side, top) or range image
    → Apply standard 2D CNN on each projection
    → Fuse multi-view features
```

- Reuses mature 2D CNN infrastructure
- Loses depth continuity at projection boundaries

---

## Key Differences at a Glance

| Property | 2D CNN | Voxel 3D CNN | PointNet | DGCNN |
|----------|--------|--------------|----------|-------|
| Input | Image grid | Voxel grid | Point set | Point set |
| Permutation invariant | N/A | Yes | Yes | Yes |
| Local geometry | Via convolution | Via convolution | Weak (PointNet) | Strong (edge conv) |
| Memory efficiency | High | Low (dense voxels) | High | High |
| Translation equivariant | Yes | Yes | No | No |
| Rotation invariant | No | No | Partial (T-Net) | No |
| Computational cost | Low | High | Medium | Medium |

---

## The Equivariance Problem in 3D

A 2D CNN is equivariant to 2D translations because the convolution kernel slides over the image grid. For 3D point clouds there is **no grid** — point ordering is arbitrary and point density varies. This forces 3D architectures to rely on either:

- **Symmetric functions** (PointNet: max-pool) — global, loses local structure
- **Dynamic neighborhood graphs** (DGCNN) — local, but more expensive
- **Hierarchical sampling** (PointNet++) — balances local and global

---

## When to Use Each Approach

| Scenario | Recommended approach |
|----------|----------------------|
| Dense voxel scan, moderate resolution | Sparse 3D CNN (MinkowskiEngine) |
| Raw LiDAR / photogrammetry point cloud | PointNet++ or DGCNN |
| Real-time inference, limited compute | PointNet |
| Need fine-grained surface detail | DGCNN or PointNet++ |
| 2D RGB + depth (RGBD) | Projection-based or point-based fusion |
| Large-scale outdoor scene (GIS) | Sparse 3D CNN or hierarchical PointNet++ |

---

## Key Papers

| Paper | Contribution |
|-------|-------------|
| [LeCun et al., 1998](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf) | Foundational 2D CNN (LeNet) |
| [Maturana & Scherer, VoxNet (2015)](https://www.ri.cmu.edu/pub_files/2015/9/voxnet_maturana_scherer_iros15.pdf) | First practical volumetric 3D CNN |
| [Wu et al., 3D ShapeNets (2015)](https://arxiv.org/abs/1406.5670) | Deep belief networks on voxel grids |
| [Qi et al., PointNet (2017)](https://arxiv.org/abs/1612.00593) | Point-based DL, permutation invariance |
| [Qi et al., PointNet++ (2017)](https://arxiv.org/abs/1706.02413) | Hierarchical local feature learning |
| [Wang et al., DGCNN (2019)](https://arxiv.org/abs/1801.07829) | Dynamic graph edge convolutions |
| [Graham et al., SparseConvNet (2018)](https://arxiv.org/abs/1706.01307) | Sparse 3D convolutions for efficiency |
| [Zhao et al., Point Transformer (2021)](https://arxiv.org/abs/2012.09164) | Self-attention on 3D point neighborhoods |

---

## Interactive Learning

**[TensorFlow Playground](https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.60858&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false)** — an in-browser neural network simulator by Google. No installation needed.

The link above opens a pre-configured network that demonstrates how a small neural network (4 → 2 hidden units, tanh activation) learns to separate a circular dataset. You can experiment live with:

| Parameter | What it shows |
|-----------|---------------|
| **Layers / neurons** | How depth and width affect the learned decision boundary |
| **Activation function** | tanh vs ReLU vs sigmoid — non-linearity is what makes deep learning powerful |
| **Learning rate** | Too high → diverges, too low → slow convergence |
| **Regularization** | L1/L2 penalty to reduce overfitting |
| **Dataset** | Circle, XOR, Gaussian, spiral — each requires different network capacity |
| **Noise** | Robustness of the learned boundary under noisy data |

> **Try this:** increase the noise to 50, add a third hidden layer, and watch whether the network still converges. Then switch the dataset to "Spiral" — one of the hardest to separate — and see how many layers you need.

This is the 2D classification analogue of what the PointNet classifier does in 3D: learning a non-linear boundary between *normal* and *anomalous* geometries.
