# Chapter2 README

本章主题是：CUDA 编程模型入门。

这部分内容主要围绕下面几件事展开：

- 主机端和设备端的基本分工
- `grid`、`block`、`thread` 的组织方式
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim` 的区别
- kernel 的启动方式
- 如何把串行 `for` 循环改写成并行思路

## 文件说明

| 路径 | 中文名称 | 作用 |
| --- | --- | --- |
| `src/0_hello_world.cu` | CUDA Hello World 入门示例 | 观察 CPU 和 GPU 的最小打印示例 |
| `src/1_check_dimension.cu` | CUDA 线程维度检查示例 | 打印线程和线程块相关内建变量 |
| `src/2_grid_block.cu` | CUDA 网格与线程块关系示例 | 观察 `block.x` 改变后 `grid.x` 如何变化 |
| `src/10_check_dimension.cu` | CUDA 配置维度与内建变量打印示例 | 区分主机端配置变量和设备端内建变量 |
| `src/11_test.cu` | CUDA 线程索引输出测试示例 | 观察 kernel 异步执行和设备端输出行为 |
| `docs/CUDA_编程模型概述_笔记.md` | CUDA 编程模型概述笔记 | 本章的概念整理和学习记录 |
| `bin/` | 本章可执行文件目录 | 保存 `nvcc` 编译生成的可执行文件 |

## 推荐阅读顺序

1. 先读 `docs/CUDA_编程模型概述_笔记.md`
2. 再看 `src/0_hello_world.cu`
3. 再看 `src/1_check_dimension.cu` 和 `src/2_grid_block.cu`
4. 最后看 `src/10_check_dimension.cu` 和 `src/11_test.cu`

## 编译运行示例

```bash
cd Chapter2
nvcc src/0_hello_world.cu -o bin/hello_world && ./bin/hello_world
nvcc src/1_check_dimension.cu -o bin/1_check_dimension && ./bin/1_check_dimension
nvcc src/2_grid_block.cu -o bin/2_grid_block && ./bin/2_grid_block
nvcc src/10_check_dimension.cu -o bin/10_check_dimension && ./bin/10_check_dimension
nvcc src/11_test.cu -o bin/11_test && ./bin/11_test
```

## 维护约定

- `.cu` 文件开头统一保留中文文件名和作者信息
- 代码文件只放源码，不在源码末尾混入 Markdown 说明
- 文字解释优先放到本章 README 或笔记文件中
- 编译产物统一放到 `bin/` 或仓库根目录的 `build/obj/`
