# HPC / TD CUDA 学习仓库

这是一个按章节整理的 CUDA 学习仓库，当前主要记录：

- 示例代码
- 章节笔记
- 运行时观察和概念验证
- 编译生成的可执行文件和目标文件

## 目录结构

```text
.
├── Chapter2/
│   ├── src/
│   ├── docs/
│   └── bin/
├── Chapter3/
│   ├── src/
│   ├── docs/
│   └── bin/
├── build/
│   └── obj/
└── README.md
```

## 当前内容

### `Chapter2`

主题：CUDA 编程模型入门

- `Chapter2/src/`：保存本章所有 `.cu` 源码
- `Chapter2/docs/`：保存本章 README 和学习笔记
- `Chapter2/bin/`：保存本章编译生成的可执行文件

### `Chapter3`

当前目录已按同样结构预留，后续可继续按章节扩展。

### `build/obj`

保存编译阶段生成的 `.o` 目标文件。

## 建议的文件使用方式

- 笔记优先看 `Chapter2/docs/CUDA_编程模型概述_笔记.md`
- 章节说明优先看 `Chapter2/docs/README.md`
- 示例代码按编号由小到大阅读
- 源码、文档、编译产物分别放在 `src/`、`docs/`、`bin/` 或 `build/obj/`
- 每个 `.cu` 文件只保留源码，说明性内容优先放到对应 README 或笔记中

## 编译示例

在仓库根目录执行：

```bash
nvcc Chapter2/src/0_hello_world.cu -o Chapter2/bin/hello_world
nvcc Chapter2/src/1_check_dimension.cu -o Chapter2/bin/1_check_dimension
nvcc Chapter2/src/2_grid_block.cu -o Chapter2/bin/2_grid_block
```

## 说明

- `Chapter2/bin/` 和 `build/obj/` 中的内容都属于编译产物
- 后续如果继续扩展，建议每一章都保持同样的 `src/`、`docs/`、`bin/` 结构
