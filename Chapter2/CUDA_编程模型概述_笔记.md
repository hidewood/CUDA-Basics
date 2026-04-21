# CUDA 编程模型概述笔记

基于文章《[〖CUDA 基础〗2.0 CUDA编程模型概述（一）](https://face2ai.com/CUDA-F-2-0-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B01/)》整理，并结合当前目录中的示例程序进行了适合入门复习的重写。

## 1. 这篇文章主要讲了什么

这篇文章的核心目标，是帮助初学者建立 CUDA 编程的整体框架。  
它不是只讲某一个语法点，而是把下面几部分连起来看：

- CUDA 程序的主机端和设备端分工
- 主机内存与设备内存的区别
- CUDA 中的内存管理方式
- 线程、线程块、网格的组织方式
- kernel 的启动方式
- 用一个简单的向量加法例子串起完整流程

可以把它理解成：在正式学习 CUDA 性能优化之前，先搭好“程序是怎么跑起来的”这套骨架。

## 2. CUDA 编程模型的整体视角

CUDA 是一种异构并行编程模型。  
在 CUDA 程序里，通常同时存在两类角色：

- Host：CPU 以及主机内存
- Device：GPU 以及设备内存

它们默认是分离的。也就是说：

- CPU 端创建的数据，GPU 不能直接默认访问
- GPU 端分配的数据，CPU 也不能直接当普通内存使用

因此，一个完整的 CUDA 程序通常会经历下面几个阶段：

1. 在主机端准备输入数据
2. 在设备端分配显存
3. 把数据从主机拷贝到设备
4. 配置 `grid` 和 `block`
5. 启动 kernel，在 GPU 上并行执行
6. 把结果从设备拷回主机
7. 在主机端检查结果并释放资源

这也是 CUDA 入门程序最典型的执行主线。

## 3. CUDA 编程结构

从编程结构上看，CUDA 程序通常分成两部分：

- 主机代码：在 CPU 上运行，负责调度、分配内存、拷贝数据、启动 kernel
- 设备代码：在 GPU 上运行，负责真正的大规模并行计算

主机代码一般是串行控制逻辑，设备代码则由很多线程并行执行相同的函数体。

例如：

```cpp
kernel<<<grid, block>>>(args);
```

这行代码的含义是：

- 由主机端发起一次 kernel 启动
- GPU 会根据 `grid` 和 `block` 的配置创建大量线程
- 每个线程执行同一个 kernel 函数

需要特别注意的是，kernel 启动后，控制权通常会很快返回主机端，因此主机和设备的执行在时间上可能是重叠的。

## 4. 内存管理

### 4.1 Host 和 Device 内存

CUDA 初学时最重要的一件事，是时刻分清楚数据到底在：

- 主机内存
- 设备内存

如果把设备指针当成主机指针来用，或者把主机指针误传给只接受设备内存的逻辑，就很容易出错。

一个很常见的命名习惯是：

- `a_h`：host 端数据
- `a_d`：device 端数据

这种命名方式很值得保留，因为它能明显减少“地址混用”的错误。

### 4.2 常见 CUDA 内存管理 API

原文把标准 C 和 CUDA API 做了对照，这个对照非常适合记忆：

| 标准 C | CUDA API | 作用 |
| --- | --- | --- |
| `malloc` | `cudaMalloc` | 在设备端分配内存 |
| `memcpy` | `cudaMemcpy` | 在主机/设备之间拷贝数据 |
| `memset` | `cudaMemset` | 设置设备内存内容 |
| `free` | `cudaFree` | 释放设备内存 |

### 4.3 `cudaMemcpy`

`cudaMemcpy` 是 CUDA 程序中最基础、也最关键的 API 之一，用来在不同内存空间之间传输数据。

常见方向包括：

- `cudaMemcpyHostToHost`
- `cudaMemcpyHostToDevice`
- `cudaMemcpyDeviceToHost`
- `cudaMemcpyDeviceToDevice`

在入门阶段，最常见的是下面两种：

- 把输入数据从主机拷到设备
- 把计算结果从设备拷回主机

## 5. 线程管理：CUDA 最核心的抽象

### 5.1 三层结构

CUDA 的并行组织采用分层结构：

- 一个 kernel 启动对应一个 `grid`
- 一个 `grid` 里包含多个 `block`
- 一个 `block` 里包含多个 `thread`

可以画成：

```text
grid
├─ block 0
│  ├─ thread 0
│  ├─ thread 1
│  └─ ...
├─ block 1
│  ├─ thread 0
│  ├─ thread 1
│  └─ ...
└─ ...
```

### 5.2 `block` 是什么

`block` 表示线程块，也就是“一组线程”。

一个 block 内的线程有两个非常重要的特性：

- 可以同步
- 可以共享共享内存

但不同 block 之间通常不能直接协作，它们在执行上相对独立。

### 5.3 `grid` 是什么

`grid` 表示网格，也就是“一次 kernel 启动所包含的所有 block 的集合”。

当任务量较大时，我们不会只用一个 block，而是用多个 block 来覆盖所有要处理的数据。

## 6. `dim3` 的含义

### 6.1 什么是 `dim3`

`dim3` 是 CUDA 提供的一个三维数据类型，通常用来定义：

- `block` 的尺寸
- `grid` 的尺寸

例如：

```cpp
dim3 block(256);
dim3 grid(4);
```

表示：

```cpp
block.x = 256; block.y = 1; block.z = 1;
grid.x  = 4;   grid.y  = 1; grid.z  = 1;
```

如果只传一个参数，另外两个维度默认是 `1`。

### 6.2 为什么 `dim3` 是三维的

因为 CUDA 线程布局天然支持 1 维、2 维、3 维。

这使它能够自然地映射到不同类型的数据：

- 一维数组：常用 1D 配置
- 图像、矩阵：常用 2D 配置
- 体数据、三维空间网格：常用 3D 配置

例如：

```cpp
dim3 block(16, 16);
dim3 grid(64, 64);
```

就很适合表示二维图像上的线程布局。

### 6.3 `dim3` 和设备端内置索引的区别

根据原文，主机端常手工定义的是 `dim3`，而设备端 kernel 里看到的索引变量底层基于 `uint3`。

可以这样理解：

- `dim3`：主机端配置启动参数时使用
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim`：设备端执行时可见的内置变量

`dim3` 是你“配置”的东西。  
内置索引变量是 GPU 线程“运行时看到”的东西。

## 7. 线程索引相关概念

CUDA 提供了几组非常重要的内置变量来区分线程和线程块。

### 7.1 `threadIdx`

`threadIdx` 表示线程在线程块中的位置索引。

常见字段：

- `threadIdx.x`
- `threadIdx.y`
- `threadIdx.z`

例如：

```cpp
int i = threadIdx.x;
```

表示当前线程在 block 内沿 `x` 方向的编号。

### 7.2 `blockIdx`

`blockIdx` 表示线程块在整个网格中的位置索引。

常见字段：

- `blockIdx.x`
- `blockIdx.y`
- `blockIdx.z`

例如：

```cpp
int bx = blockIdx.x;
```

表示当前线程所在的 block 是网格中的第几个 block。

### 7.3 `blockDim`

`blockDim` 表示当前 block 的尺寸。

常见字段：

- `blockDim.x`
- `blockDim.y`
- `blockDim.z`

例如，如果你定义：

```cpp
dim3 block(256);
```

那么 kernel 内通常会看到：

```cpp
blockDim.x == 256
blockDim.y == 1
blockDim.z == 1
```

### 7.4 `gridDim`

`gridDim` 表示整个 grid 的尺寸。

常见字段：

- `gridDim.x`
- `gridDim.y`
- `gridDim.z`

例如，如果你定义：

```cpp
dim3 grid(4);
```

那么 kernel 内通常会看到：

```cpp
gridDim.x == 4
gridDim.y == 1
gridDim.z == 1
```

## 8. 如何理解 `grid` 和 `block`

这两个概念是 CUDA 初学阶段最容易混的。

可以用一句话区分：

- `block` 决定一组里有多少线程
- `grid` 决定总共有多少组

假设：

```cpp
dim3 block(256);
dim3 grid(4);
```

那么总线程数为：

```cpp
256 * 4 = 1024
```

也就是说，GPU 会创建 4 个 block，每个 block 里有 256 个线程。

### 8.1 为什么要同时有 `grid` 和 `block`

因为 CUDA 不是把所有线程都扔进一个平铺的大池子里，而是刻意分成“块内协作、块间独立”的层次结构。

这样做有几个好处：

- 便于线程同步
- 便于共享内存使用
- 更容易映射到底层硬件
- 程序更容易在不同 GPU 上扩展执行

## 9. `<<< >>>` 的含义

CUDA 使用一种特有的 kernel 启动语法：

```cpp
kernel<<<grid, block>>>(args);
```

它表示：

- 启动一个名为 `kernel` 的 GPU 函数
- `grid` 指定网格大小
- `block` 指定线程块大小

例如：

```cpp
sumArraysGPU<<<grid, block>>>(a_d, b_d, res_d);
```

含义是：

- 创建 `grid.x * grid.y * grid.z` 个 block
- 每个 block 中创建 `block.x * block.y * block.z` 个线程
- 所有线程共同执行 `sumArraysGPU`

## 10. 全局线程索引的基本计算

在最简单的一维情况下，一个线程对应的全局下标常写为：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

它的含义是：

- `blockIdx.x * blockDim.x`：跳过前面所有 block 的线程数
- `threadIdx.x`：再加上当前线程在本 block 内的偏移

这个公式是 CUDA 初学时最关键的公式之一，因为它把：

- 块编号
- 块大小
- 线程编号

组合成了“当前线程应该处理哪一个数据元素”的全局编号。

## 11. 向量加法示例的核心流程

原文用一个向量加法程序演示了完整 CUDA 程序的基本结构。它大致分成以下步骤：

1. 在主机端创建并初始化输入数组
2. 在设备端用 `cudaMalloc` 分配数组空间
3. 用 `cudaMemcpy` 把输入数据拷到 GPU
4. 配置 `block` 和 `grid`
5. 启动向量加法 kernel
6. 把结果从 GPU 拷回主机
7. 在主机端验证结果是否正确
8. 释放主机和设备上的内存

它说明了一件事：CUDA 程序不只是写 kernel，真正的完整应用还包括数据准备、内存管理、结果回传和验证。

## 12. 结合当前代码目录理解

当前目录中的两个例子，正好对应原文中线程组织的两个基础概念。

### 12.1 `1_check_dimension.cu`

这个例子主要用于打印：

- `threadIdx`
- `blockIdx`
- `blockDim`
- `gridDim`

它帮助我们观察：

- 一个 kernel 到底启动了多少线程
- 每个线程怎么看待自己在 block 和 grid 中的位置

如果配置是：

```cpp
int nElem = 6;
dim3 block(3);
dim3 grid((nElem + block.x - 1) / block.x);
```

那么：

- `block = (3, 1, 1)`
- `grid = (2, 1, 1)`

总线程数为 6。

### 12.2 `2_grid_block.cu`

这个例子主要用于观察：

- 当 `nElem` 固定时
- `block.x` 改变会怎样影响 `grid.x`

例如：

- `block.x = 1024` 时，`grid.x = 1`
- `block.x = 512` 时，`grid.x = 2`
- `block.x = 256` 时，`grid.x = 4`
- `block.x = 128` 时，`grid.x = 8`

它说明：

- `block.x` 越大，所需 block 数越少
- `block.x` 越小，所需 block 数越多

常见计算公式是：

```cpp
grid.x = (nElem + block.x - 1) / block.x;
```

或者等价写法：

```cpp
grid.x = (nElem - 1) / block.x + 1;
```

这两种写法本质上都是“向上取整”。

## 13. 初学 CUDA 时最容易混淆的点

### 13.1 `block.x` 和 `blockDim.x`

- `block.x`：主机端变量 `block` 的成员，表示你打算怎样配置 block
- `blockDim.x`：kernel 内置变量，表示 GPU 线程实际看到的 block 尺寸

通常在启动后，这两个值对应一致，但它们出现的语境不同。

### 13.2 `threadIdx.x` 和 `blockIdx.x`

- `threadIdx.x`：线程在本 block 里的编号
- `blockIdx.x`：当前 block 在整个 grid 里的编号

### 13.3 `dim3` 和三维坐标

虽然很多入门例子只写一维：

```cpp
dim3 block(256);
```

但它本质仍然是三维结构，只是：

```cpp
block.y = 1;
block.z = 1;
```

因此 `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 都有 `x/y/z` 三个字段。

## 14. 学完这篇文章后应该记住什么

至少要记住下面几件事：

1. CUDA 程序分主机端和设备端，二者内存默认分离
2. 数据常常需要通过 `cudaMemcpy` 在 host 和 device 之间传输
3. 一个 kernel 对应一个 `grid`
4. 一个 `grid` 中包含多个 `block`
5. 一个 `block` 中包含多个 `thread`
6. `dim3` 用来定义 `grid` 和 `block` 的尺寸
7. `threadIdx` 和 `blockIdx` 用来给线程定位
8. 常见一维全局索引公式是 `blockIdx.x * blockDim.x + threadIdx.x`
9. `<<<grid, block>>>` 是 CUDA 的 kernel 启动语法

## 15. 一句话总结

CUDA 编程模型的本质，就是：

先把数据准备好并放到 GPU 可访问的位置，再通过 `grid`、`block` 和线程索引把计算任务分配给大量线程并行执行。

## 参考

- 原文：<https://face2ai.com/CUDA-F-2-0-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B01/>
