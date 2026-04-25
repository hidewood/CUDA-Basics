[TOC]

# CUDA 编程模型概述笔记

基于下面两篇文章整理，并结合当前目录中的示例程序，重写成一份更适合入门复习的笔记：

- 《[〖CUDA 基础〗2.0 CUDA编程模型概述（一）](https://face2ai.com/CUDA-F-2-0-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B01/)》
- 《[〖CUDA 基础〗2.1 CUDA编程模型概述（二）](https://face2ai.com/CUDA-F-2-1-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B02/)》

这份笔记的目标不是堆语法点，而是把下面几件事串成一条线：

- CUDA 程序由谁控制、谁执行
- 数据在主机端和设备端之间怎样流动
- 线程、线程块、网格是怎么组织的
- kernel 是怎么启动的
- 怎样把串行 `for` 循环改写成并行思路
- 怎样验证 CUDA 程序是否真的正确

## 1. 整体图景

CUDA 是一种异构并行编程模型。

在一个 CUDA 程序里，通常同时有两套执行环境：

- Host：主机端，通常指 CPU 和主机内存
- Device：设备端，通常指 GPU 和显存

可以把它理解成：

- CPU 负责控制程序流程
- GPU 负责大规模并行计算

所以一个典型 CUDA 程序的主线通常是：

1. 在主机端准备输入数据
2. 在设备端分配显存
3. 把数据从主机拷到设备
4. 配置 `grid` 和 `block`
5. 启动 kernel，让 GPU 并行计算
6. 把结果从设备拷回主机
7. 在主机端验证结果并释放资源

## 2. Host 和 Device

### 2.1 为什么叫主机端和设备端

在 CUDA 语境里，通常就是：

- `host` 指 CPU 侧
- `device` 指 GPU 侧

之所以这么命名，是因为在 CUDA 编程模型中：

- CPU 是整体控制者
- GPU 是被调用的并行计算设备

所以更准确地说，这是一种“系统角色”的命名，而不只是字面上的主次关系。

### 2.2 两边的内存默认是分离的

CUDA 初学时最容易出错的点之一，就是忘记：

- 主机内存和设备内存默认不是同一块
- CPU 端的普通指针不能直接当作 GPU 可访问指针来用
- GPU 端分配的显存，CPU 也不能直接像普通数组那样访问

一个很常见、也很推荐的命名习惯是：

- `a_h`：host 端数据
- `a_d`：device 端数据

这种命名方式非常值得保留，因为它能明显减少“地址混用”的错误。

### 2.3 常见内存管理 API

| 标准 C | CUDA API | 作用 |
| --- | --- | --- |
| `malloc` | `cudaMalloc` | 在设备端分配内存 |
| `memcpy` | `cudaMemcpy` | 在主机和设备之间拷贝数据 |
| `memset` | `cudaMemset` | 设置设备内存内容 |
| `free` | `cudaFree` | 释放设备内存 |

`cudaMemcpy` 在入门阶段最常见的两个方向是：

- `cudaMemcpyHostToDevice`
- `cudaMemcpyDeviceToHost`

## 3. CUDA 的线程组织

CUDA 的并行执行不是“直接启动很多散乱线程”，而是有明确层级结构。

### 3.1 三层结构

- 一次 kernel 启动对应一个 `grid`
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

### 3.2 为什么不把所有线程放进一个大池子

因为 CUDA 故意把线程分成 block 和 grid 两层，这样做有几个好处：

- block 内线程更容易协作
- block 内线程可以同步
- block 内线程可以使用共享内存
- block 之间相对独立，更容易扩展到不同规模的 GPU

所以：

- `block` 不是随便分组
- `grid` 和 `block` 是 CUDA 编程模型的核心结构

## 4. `dim3`、`grid` 和 `block`

### 4.1 `dim3` 是什么

`dim3` 是 CUDA 提供的一个三维类型，通常用来定义：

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

如果只传一个参数，另外两个维度默认都是 `1`。

### 4.2 `block` 和 `grid` 本质上是什么

例如：

```cpp
dim3 block(256);
dim3 grid((nElem + block.x - 1) / block.x);
kernel<<<grid, block>>>();
```

这里的：

- `block` 是主机端自己定义的变量
- `grid` 也是主机端自己定义的变量

它们本质上是 kernel 的启动配置。

也就是说：

- `block` 表示每个 block 里放多少线程
- `grid` 表示总共启动多少个 block

所以：

- `block.x`、`grid.x` 可以在 `main()` 里打印
- 因为它们就是主机端变量

## 5. 设备端内建变量

当 kernel 真正在 GPU 上执行时，每个线程都能看到一组 CUDA 提供的内建变量：

- `threadIdx`
- `blockIdx`
- `blockDim`
- `gridDim`

它们都只能在设备端使用。

### 5.1 `threadIdx`

`threadIdx` 表示当前线程在当前 block 内部的位置。

常见字段：

- `threadIdx.x`
- `threadIdx.y`
- `threadIdx.z`

### 5.2 `blockIdx`

`blockIdx` 表示当前 block 在整个 grid 中的位置。

常见字段：

- `blockIdx.x`
- `blockIdx.y`
- `blockIdx.z`

### 5.3 `blockDim`

`blockDim` 表示当前 block 的尺寸，也就是：

- 这个 block 一共有多少线程

### 5.4 `gridDim`

`gridDim` 表示整个 grid 的尺寸，也就是：

- 这次 kernel 启动一共有多少个 block

### 5.5 最容易混淆的区别

这几组名字之所以容易混，是因为它们都在描述线程组织，但描述角度不同。

最值得直接记住的是：

- `block`、`grid`：主机端配置变量
- `blockDim`、`gridDim`：设备端看到的尺寸信息
- `threadIdx`、`blockIdx`：设备端看到的位置索引

一句话区分：

- `Dim` 说的是大小
- `Idx` 说的是位置

再压缩成一句更实用的话：

- `block/grid` 是你在主机端写的
- `blockDim/gridDim` 是 GPU 告诉线程“这次有多大”
- `threadIdx/blockIdx` 是 GPU 告诉线程“你在哪”

### 5.6 有没有 `gridIdx`

标准 CUDA 中没有 `gridIdx` 这个内建变量。

原因很简单：

- `grid` 已经是一次 kernel 启动的最外层
- 不存在“grid 再属于更大容器”的编号需求

所以 CUDA 里有：

- `gridDim`

但没有：

- `gridIdx`

## 6. kernel 的启动与执行

### 6.1 启动语法

CUDA 使用一种特殊语法启动 kernel：

```cpp
kernel<<<grid, block>>>(args);
```

这里：

- `<<< >>>` 里放的是并行执行配置
- `()` 里放的是普通函数参数

也就是说：

- `grid` 和 `block` 决定“怎么组织线程”
- `args` 决定“线程拿什么数据来计算”

### 6.2 同样线程数，不同组织结构

例如：

```cpp
kernel<<<1, 32>>>(args);
kernel<<<32, 1>>>(args);
```

这两者总线程数都是 32，但组织方式完全不同：

- 前者是 1 个 block，每个 block 32 个线程
- 后者是 32 个 block，每个 block 1 个线程

这说明：

- 线程总数重要
- 线程如何组织成 block 和 grid 也同样重要

### 6.3 kernel launch 默认对主机异步

当主机端执行：

```cpp
kernel<<<grid, block>>>(args);
```

通常表示：

- 主机把启动请求发给 GPU
- 主机线程一般不会默认等 kernel 执行结束
- CPU 会继续往下执行后面的代码

所以 kernel launch 对主机通常是异步的。

### 6.4 `cudaDeviceSynchronize`

如果希望主机显式等待 GPU 执行完成，可以写：

```cpp
cudaDeviceSynchronize();
```

注意位置非常重要，通常应该是：

```cpp
kernel<<<grid, block>>>(args);
cudaDeviceSynchronize();
```

而不是反过来。

### 6.5 为什么 kernel 里的 `printf` 往往成批出现

GPU 不是按“线程 A 从头跑到尾，再线程 B 从头跑到尾”的方式来思考的。

更接近的理解是：

- 一批线程一起推进到第一条语句
- 再一起推进到第二条语句
- 再一起推进到第三条语句

所以如果 kernel 里有三条 `printf`，你常看到的现象是：

- 第一条先出现很多次
- 然后第二条出现很多次
- 最后第三条出现很多次

这不是简单意义上的随机，而是 GPU 并行执行模型和输出缓冲共同作用的结果。

## 7. 全局线程索引

在最常见的一维情况下，一个线程对应的全局下标通常写成：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

它的含义是：

- `blockIdx.x * blockDim.x`：跳过前面所有完整 block 的线程数
- `threadIdx.x`：再加上当前线程在本 block 内的偏移

这个公式非常重要，因为它把：

- block 的编号
- block 的大小
- 线程在 block 内的编号

组合成了一个全局唯一的一维编号。

例如：

```cpp
dim3 block(3);
dim3 grid(2);
```

那么 6 个线程对应的全局下标分别是：

- `blockIdx.x = 0, threadIdx.x = 0` 时，`i = 0`
- `blockIdx.x = 0, threadIdx.x = 1` 时，`i = 1`
- `blockIdx.x = 0, threadIdx.x = 2` 时，`i = 2`
- `blockIdx.x = 1, threadIdx.x = 0` 时，`i = 3`
- `blockIdx.x = 1, threadIdx.x = 1` 时，`i = 4`
- `blockIdx.x = 1, threadIdx.x = 2` 时，`i = 5`

## 8. 从串行 `for` 到并行线程

这是 CUDA 入门时最重要的思维转换之一。

### 8.1 串行 `for` 的本质

例如下面这个串行版本：

```cpp
void sumArraysOnHost(float *A, float *B, float *C, const int N)
{
    for (int i = 0; i < N; i++)
        C[i] = A[i] + B[i];
}
```

它的本质是：

- 只有一个执行流
- 同一个线程让 `i` 从 `0` 走到 `N - 1`
- 每次循环处理一个元素

也就是说，本来是：

```text
先算 C[0]
再算 C[1]
再算 C[2]
...
最后算 C[N-1]
```

### 8.2 并行化的核心思想

把 `for` 并行化，不是机械地把 `for` 删除掉，而是把原来循环中的“每一次迭代”拆给不同线程。

最核心的一句话是：

- 原来是一个线程自己做很多次
- 现在是很多线程每人做一次

也就是把：

- 串行代码中的循环变量 `i`

映射成：

- 并行代码中的线程编号 `i`

### 8.3 最简单的思想演示

原文里的演示是：

```cpp
__global__ void sumArraysOnGPU(float *A, float *B, float *C)
{
    int i = threadIdx.x;
    C[i] = A[i] + B[i];
}
```

这段代码表达的思想是：

- 第 0 个线程处理 `C[0]`
- 第 1 个线程处理 `C[1]`
- 第 2 个线程处理 `C[2]`
- 很多线程同时做

所以这段代码的价值主要是帮助理解：

- 串行 `for` 中的 `i`
- 可以变成线程自己的索引

### 8.4 为什么这个“简单并行版”本身不完整

这段演示代码并不是完整可扩展的 CUDA 写法，原因有几个：

1. 它只用了 `threadIdx.x`

这意味着它只适合“一个 block 就能放下全部线程”的小场景。

如果有多个 block，不同 block 里的 `threadIdx.x` 会重复，所以不能唯一表示全局线程编号。

2. 它没有边界检查

如果启动的线程数大于数组长度，直接访问 `A[i]`、`B[i]`、`C[i]` 就可能越界。

3. 它不是完整程序

真正可运行的 CUDA 程序还需要：

- 主机端准备数据
- 分配设备内存
- 把数据拷到设备
- 启动 kernel
- 把结果拷回主机

### 8.5 更常见、更完整的一维写法

更常见的 kernel 写法通常是：

```cpp
__global__ void sumArraysOnGPU(float *A, float *B, float *C, const int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}
```

这个版本多了两件非常关键的事：

- 用全局索引 `i` 唯一标识整个 grid 中的线程
- 用 `if (i < N)` 防止越界

### 8.6 什么样的 `for` 适合并行化

并不是所有 `for` 都能直接并行化。

像向量加法这种很适合，因为每次循环之间互不依赖：

```cpp
C[i] = A[i] + B[i];
```

第 `i` 次计算不依赖第 `i - 1` 次的结果，所以不同线程可以独立完成不同元素的计算。

但如果是这种：

```cpp
for (int i = 1; i < N; i++)
    A[i] = A[i - 1] + 1;
```

就不适合直接这样并行化，因为：

- `A[i]` 依赖 `A[i - 1]`
- 相邻迭代之间有数据依赖

所以“把 `for` 并行化”的真正前提是：

- 每次循环迭代最好彼此独立

### 8.7 一句话总结

`for` 并行化的本质，就是把“一个线程按顺序做 N 次”，改成“很多线程各自做 1 次”，并让循环变量 `i` 映射成线程索引。

## 9. 核函数的声明与限制

### 9.1 `__global__`

kernel 的声明形式通常是：

```cpp
__global__ void kernel_name(args);
```

它表示：

- 这是一个在设备端执行的函数
- 它可以从主机端发起调用
- 它必须返回 `void`

### 9.2 常见限定符

| 限定符 | 执行位置 | 调用位置 | 说明 |
| --- | --- | --- | --- |
| `__global__` | 设备端 | 主机端发起调用 | 用于 kernel，必须返回 `void` |
| `__device__` | 设备端 | 设备端调用 | 只给 GPU 用的函数 |
| `__host__` | 主机端 | 主机端调用 | 普通 C/C++ 函数默认就是这个语义 |

### 9.3 入门时最该记住的几个限制

1. kernel 运行在设备端
2. kernel 必须返回 `void`
3. kernel 启动对主机通常是异步的
4. 主机端代码和设备端代码不是同一个执行环境

## 10. 验证与错误处理

### 10.1 为什么 CUDA 程序要尽早验证

CUDA 程序比普通串行程序更容易出现“错在前面，暴露在后面”的情况，因为它同时涉及：

- 主机端和设备端
- 异步执行
- 数据拷贝

所以非常推荐的习惯是：

- 每写完一小块就立刻验证

### 10.2 一个典型验证流程

以向量加法为例，一个靠谱的验证思路通常是：

1. 在 CPU 上先算一份参考结果
2. 在 GPU 上算一份结果
3. 把 GPU 结果拷回主机
4. 对比两者是否一致

这比只看“程序跑没跑起来”更可靠。

### 10.3 调试时可以先退回到 `<<<1,1>>>`

如果你怀疑自己的并行逻辑还没理顺，可以先用：

```cpp
kernel<<<1, 1>>>(args);
```

这会让问题更接近串行思维，方便先确认最基础的逻辑对不对。

### 10.4 错误检查的基本思想

CUDA API 调用最好都检查返回值。

原文给出的 `CHECK` 宏思想非常实用：

```cpp
#define CHECK(call)                                    \
{                                                      \
    const cudaError_t error = call;                    \
    if (error != cudaSuccess)                          \
    {                                                  \
        printf("ERROR: %s:%d,", __FILE__, __LINE__);   \
        printf("code:%d,reason:%s\n",                  \
               error, cudaGetErrorString(error));      \
        exit(1);                                       \
    }                                                  \
}
```

它的核心就是：

- 每次调用 CUDA API 后都检查是否成功
- 如果失败，就把错误位置和原因立刻打印出来

入门阶段，尤其建议检查：

- `cudaMalloc`
- `cudaMemcpy`
- `cudaDeviceSynchronize`

对于 kernel，本身启动语法不直接返回错误码，所以常见做法是配合：

```cpp
cudaGetLastError();
cudaDeviceSynchronize();
```

一起使用，帮助发现启动错误和运行错误。

## 11. 结合当前代码目录理解

### 11.1 `1_check_dimension.cu`

这个例子主要用于打印：

- `threadIdx`
- `blockIdx`
- `blockDim`
- `gridDim`

它适合帮助理解：

- 一个 kernel 启动后到底有多少线程
- 每个线程怎样看待自己在 block 和 grid 中的位置

### 11.2 `2_grid_block.cu`

这个例子主要用于观察：

- 当 `nElem` 固定时
- `block.x` 如何影响 `grid.x`

常见公式是：

```cpp
grid.x = (nElem + block.x - 1) / block.x;
```

它本质上就是向上取整。

### 11.3 `10_check_dimension.cu`

这个例子帮助区分两类东西：

- 主机端配置变量：`grid`、`block`
- 设备端内建变量：`blockIdx`、`threadIdx`、`blockDim`、`gridDim`

最关键的判断原则是：

- 想打印 `grid`、`block`，在 `main()` 里打印
- 想打印 `blockIdx`、`threadIdx`、`blockDim`、`gridDim`，在 kernel 里打印

### 11.4 `11_test.cu`

这个例子帮助理解两个现象：

1. kernel launch 对主机默认是异步的
2. kernel 里的多个 `printf` 往往会按“同一条语句成批输出”的样子出现

如果想稳定看到设备端输出，通常需要在 kernel 启动后调用：

```cpp
cudaDeviceSynchronize();
```

## 12. 学完这部分后至少要记住什么

1. CUDA 程序分主机端和设备端，两边默认内存分离
2. 数据通常要通过 `cudaMemcpy` 在 host 和 device 之间传输
3. 一个 kernel 启动对应一个 `grid`
4. 一个 `grid` 包含多个 `block`
5. 一个 `block` 包含多个 `thread`
6. `block`、`grid` 是主机端配置变量
7. `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 是设备端内建变量
8. 常见一维全局索引公式是 `blockIdx.x * blockDim.x + threadIdx.x`
9. `<<<grid, block>>>` 是 CUDA 的 kernel 启动语法
10. kernel launch 对主机通常是异步的
11. 很多适合并行化的 kernel，本质上是在把串行 `for` 循环拆给很多线程
12. CUDA 程序要尽早验证，并做好错误检查

## 13. 一句话总结

CUDA 编程模型的本质，就是：

先在主机端准备数据和启动配置，再让 GPU 上的大量线程按照 `grid`、`block` 和线程索引并行处理原本串行 `for` 循环里的独立任务，最后把结果取回主机验证。

## 参考

- 原文：<https://face2ai.com/CUDA-F-2-0-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B01/>
- 原文：<https://face2ai.com/CUDA-F-2-1-CUDA%E7%BC%96%E7%A8%8B%E6%A8%A1%E5%9E%8B%E6%A6%82%E8%BF%B02/>

