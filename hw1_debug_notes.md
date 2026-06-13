# HW1 Needle Autograd 开发笔记

## 1. numpy 维度操作

### transpose (swapaxes vs transpose)
- `numpy.transpose(a)` 反转**所有**轴，如 `(1,2,3)` → `(3,2,1)`
- `numpy.swapaxes(a, axis1, axis2)` 只交换**指定的两个轴**
- needle 的 `Transpose.axes` 是一个 pair `(axis1, axis2)`，不是完整置换，所以必须用 `swapaxes`
- 默认 `axes=None` 时交换最后两维：`array_api.swapaxes(a, -1, -2)`

### broadcast_to 规则
- `numpy.broadcast_to` 只能从低维到高维，不能反过来
- 右对齐比较：从最右边开始，维度相等或其中一个为 1 才能广播
- 低维数组前补 1 对齐：`(2,)` → 视为 `(1,2)` → 可广播到 `(3,2)`
- `(2,3)` 不能直接广播到 `(2,4,3)`（4 ≠ 3），但 `(2,1)` → `(2,4)` 可以
- needle **没有隐式广播**，所有维度变换必须显式写 `broadcast_to` 或 `summation`

### reshape 的作用
- `reshape` 只改变 shape，不改变数据布局
- gradient 是反向 reshape：`reshape(out_grad, node.inputs[0].cached_data.shape)`

### axis 参数：tuple vs list
- `numpy.sum(a, axis=[0])` 某些 numpy 版本不接受 list
- 必须用 `tuple(axes)` 转换

---

## 2. BroadcastTo 和 Summation 互为对偶

### BroadcastTo 的 gradient
- 对广播出来的维度做 sum 收缩回去
- 核心逻辑：右对齐比较 input shape 和 output shape
  - output 比 input 多的维度（左边补位的）：sum 掉
  - input 为 1、output 为 N 的维度：sum 掉
- 实现要点：`node.inputs[0].shape` 是输入形状，`self.shape` 是输出形状

```python
def gradient(self, out_grad, node):
    i = -1
    in_shape = node.inputs[0].shape
    out_shape = self.shape
    axes = []
    while(i + len(out_shape) >= 0):
        if (i + len(in_shape)) < 0 or out_shape[i] != in_shape[i]:
            axes.append(len(out_shape) + i)
        i -= 1
    return reshape(summation(out_grad, tuple(axes)), in_shape)
```

### Summation 的 gradient
- 对 sum 掉的维度做 broadcast 还原
- `axes=None`（全求和 → 标量）：broadcast 到原始形状，需先 reshape 成全 1
- `axes` 指定维度：reshape 先把 sum 掉的维度补 1，再 broadcast 回原形状

```python
def gradient(self, out_grad, node):
    in_shape = node.inputs[0].shape
    if self.axes is None:
        return broadcast_to(reshape(out_grad, (1,) * len(in_shape)), in_shape)
    shape = list(in_shape)
    for i in self.axes:
        shape[i] = 1
    return broadcast_to(reshape(out_grad, tuple(shape)), in_shape)
```

---

## 3. MatMul 梯度（含 batch 维度）

### 基本梯度公式
- `Z = X @ W`，则 `dX = dZ @ W^T`，`dW = X^T @ dZ`
- needle 的 `MatMul` 支持 batch matmul：`(..., m, n) @ (..., n, k)` → `(..., m, k)`

### batch 维度的处理
- 当两个输入维度数不同时（如 `(m,n) @ (b,n,k)`），较短的需要在前补批次维度
- gradient 产出的 batch 维度数可能多于输入，多余的必须 sum 掉

```python
def gradient(self, out_grad, node):
    l, r = node.inputs
    grad_l = matmul(out_grad, transpose(r))
    ndiff = len(grad_l.shape) - len(l.shape)
    if ndiff > 0:
        grad_l = summation(grad_l, axes=tuple(range(ndiff)))
    grad_r = matmul(transpose(l), out_grad)
    ndiff = len(grad_r.shape) - len(r.shape)
    if ndiff > 0:
        grad_r = summation(grad_r, axes=tuple(range(ndiff)))
    return grad_l, grad_r
```

---

## 4. MNIST 数据解析

### IDX 文件格式
- 大端序（big-endian）32 位整数：magic number, count, rows, cols
- 图像数据：`uint8` 原始字节，reshape 后除以 255 归一化到 [0, 1]
- 标签数据：`uint8` 原始字节，转 `int8`

```python
with gzip.open(image_filename) as f:
    magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
    X = np.frombuffer(f.read(), dtype=np.uint8).astype(np.float32)
    X = X.reshape((num, rows * cols)) / 255.0

with gzip.open(label_filename) as f:
    magic, num = struct.unpack(">II", f.read(8))
    y = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int8)
```

---

## 5. Softmax Loss

### 公式
- Softmax: `p_ij = exp(z_ij) / Σ_k exp(z_ik)`
- Cross-entropy: `L = -Σ_i Σ_j y_ij * log(p_ij)`
- 等价于 log-sum-exp: `L = 1/m * Σ_i [log(Σ_k exp(z_ik)) - z_i,y_i]`

### needle 实现
- 必须用 `ndl.ops.summation()`，不能用 Python 内置 `sum()`
- 原因：Tensor 没有 `__iter__`，`sum(tensor)` 直接 `TypeError`

```python
def softmax_loss(Z, y_one_hot):
    Z = ndl.ops.exp(Z)
    Z = Z / ndl.ops.broadcast_to(
        ndl.ops.reshape(ndl.ops.summation(Z, axes=(1,)), (Z.shape[0], 1)),
        Z.shape
    )
    return ndl.ops.summation(-ndl.ops.log(Z) * y_one_hot) / Z.shape[0]
```

---

## 6. ReLU

### Forward
- 必须用函数式写法，**不能原地修改**
- `numpy.maximum(a, 0)` 返回新数组，`a[a<0] = 0` 会破坏计算图中共享的数据

### Backward
- 梯度只流向输入 > 0 的位置
- mask 必须基于 `node.inputs[0]`（ReLU 的输入），不是 `out_grad`
- mask 用 `requires_grad=False` 避免被追踪

```python
def gradient(self, out_grad, node):
    mask = array_api.ones_like(node.inputs[0].numpy())
    mask[node.inputs[0].numpy() <= 0] = 0
    return out_grad * Tensor(mask, requires_grad=False)
```

---

## 7. 计算图与梯度累积

### compute_gradient_of_variables
- 使用 `sum_node_list` 而不是 Python 内置 `sum`
- `sum([t1, t2])` 等价于 `0 + t1 + t2`，产生多余的 `AddScalar(0)` 节点
- `sum_node_list([t1, t2])` 等价于 `t1 + t2`，干净
- 必须用 `gradient_as_tuple()` 而不是 `gradient()`（单输入 op 返回非 tuple 值会出错）
- dict 键检查用 `nd not in` 而不是 `nd.get() is None`

```python
def compute_gradient_of_variables(output_tensor, out_grad):
    node_to_output_grads_list = {}
    node_to_output_grads_list[output_tensor] = [out_grad]
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for node in reverse_topo_order:
        if not node.requires_grad:
            continue
        node.grad = sum_node_list(node_to_output_grads_list[node])
        if len(node.inputs) == 0:
            continue
        for nd, grad in zip(node.inputs, node.op.gradient_as_tuple(node.grad, node)):
            if not nd.requires_grad:
                continue
            if nd not in node_to_output_grads_list:
                node_to_output_grads_list[nd] = [grad]
            else:
                node_to_output_grads_list[nd].append(grad)
```

---

## 8. nn_epoch (SGD 训练)

### 数据准备
- `X` 和 `y` 是 numpy 数组，切片在 numpy 层面完成，不用 Tensor 切片
- `y` 是 1D 整数标签 `(num_examples,)`，需要用 `np.zeros((batch, num_classes))` 转 one-hot
- one-hot: `y_one_hot[np.arange(len), y_slice] = 1`

### 权重更新（关键）
- 不能用 `W1 -= lr * W1.grad`！`-=` 会创建新计算图节点链接到旧图，W1 不再是叶子，下次 backward 梯度不累积到新 W1 上，图无限增长
- 必须创建全新的 detached leaf Tensor：`W1 = ndl.Tensor(W1.numpy() - lr * W1.grad.numpy())`
- 保持 dtype 一致（float32）

```python
def nn_epoch(X, y, W1, W2, lr=0.1, batch=100):
    for i in range(0, X.shape[0], batch):
        y_slice = y[i:i+batch]
        X_batch = ndl.Tensor(X[i:i+batch], dtype="float32")
        y_one_hot = np.zeros((y_slice.shape[0], W2.shape[1]), dtype="float32")
        y_one_hot[np.arange(y_slice.shape[0]), y_slice] = 1
        y_batch = ndl.Tensor(y_one_hot)

        Z1 = ndl.ops.matmul(X_batch, W1)
        a1 = ndl.ops.relu(Z1)
        Z2 = ndl.ops.matmul(a1, W2)
        loss = softmax_loss(Z2, y_batch)
        loss.backward()

        W1 = ndl.Tensor(W1.numpy() - lr * W1.grad.numpy(), dtype="float32")
        W2 = ndl.Tensor(W2.numpy() - lr * W2.grad.numpy(), dtype="float32")
    return W1, W2
```

---

## 9. Tensor 类设计要点

| 特性 | 有/无 | 说明 |
|------|-------|------|
| `__add__`, `__mul__` | 有 | 支持 `t1 + t2` |
| `__radd__`, `__rmul__` | 有 | 支持 `scalar + tensor` |
| `__getitem__` | **无** | 不能切片 `t[0]` |
| `__iter__` | **无** | 不能 `for x in t`，不能用 `sum(t)` |
| `.shape` | 有 (property) | 调用 `realize_cached_data()` |
| `.numpy()` | 有 | 返回 numpy 副本 |
| `.backward()` | 有 | 从该节点反向传播梯度 |

- `Value` 基类没有 `.shape`，只有 `Tensor` 有
- `TensorTuple` 有 `__getitem__` 和 `__len__`，`Tensor` 没有
- 不能用 `Python sum()` 对 Tensor 求和，必须用 `ndl.ops.summation()`

---

## 10. 常见陷阱速查

| 问题 | 错误写法 | 正确写法 |
|------|---------|---------|
| transpose | `np.transpose(a)` 或 `a.T` | `np.swapaxes(a, axis1, axis2)` |
| sum 全轴 | `axes=None` 遍历 None | 显式检查 `if self.axes is None` |
| sum axis 类型 | `axis=[0]` (list) | `axis=(0,)` (tuple) |
| broadcast grad | 用 `node.shape` | 用 `node.inputs[0].shape` |
| matmul batch | 忽略 batch 对齐 | sum 掉多余 batch 维度 |
| softmax 求和 | `sum(tensor)` | `ndl.ops.summation(tensor)` |
| ReLU mask | 基于 `out_grad` | 基于 `node.inputs[0]` |
| 权重更新 | `W1 -= lr * grad` | `W1 = ndl.Tensor(W1.numpy() - lr * grad.numpy())` |
| one-hot shape | `np.zeros_like(X_batch)` | `np.zeros((len(y), num_classes))` |
| gradient_as_tuple | `op.gradient(...)` | `op.gradient_as_tuple(...)` |
| grad 列表和 | `sum(list_of_tensors)` | `sum_node_list(list_of_tensors)` |
