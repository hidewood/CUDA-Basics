[TOC]

# 核函数
> 核函数就是在CUDA模型上诸多线程中运行的那段串行代码，这段代码是在设备上运行的，用NVCC进行编译，产生的机器码是GPU的机器码

## 启动核函数
启动核函数需要通过以下所述的ANSI C扩展出的CUDA C指令：
```CUDA
kernel_name<<<grid, block>>>(argument list);
```
其中：
- `grid`代表一个网格内的块数目
- `block`代表一个块内的线程数

由于CPU与GPU的异步性，所以为了避免我们的设备端代码还未执行完成主机端就退出了，我们可以使用下面指令使主机等待设备端运行完成：
1. 显式方法
```CUDA
cudaError_t cudaDeviceSynchronize(void);
```

2. 隐式方法
使用`cudaMemcpy`等函数隐式说明，主机端必须等待设备端计算完成

## 编写核函数
**核函数模板**：
```CUDA
__global__ void kernel_name(argument list);
```

核函数编写的限制：
1. 只能访问设备内存
2. 必须有void返回类型
3. 不支持可变数量的参数
4. 不支持静态变量
5. 显示异步行为

## 验证核函数
每个代码小块都进行测试

# 错误处理
对错误进行防御性处理：
```CUDA
#define CHECK(call)\
{\
  const cudaError_t error=call;\
  if(error!=cudaSuccess)\
  {\
      printf("ERROR: %s:%d,",__FILE__,__LINE__);\
      printf("code:%d,reason:%s\n",error,cudaGetErrorString(error));\
      exit(1);\
  }\
```




