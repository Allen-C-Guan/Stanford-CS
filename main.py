import torch
import ctypes

def torch_memory_test():
    '''
    基本方法：
    '''
    # 创建一个张量
    x = torch.randn(200, 1000)  # float32，1000x1000 = 1e6 个元素

    print("尺寸:", x.shape)
    print("数据类型:", x.dtype)
    print("元素个数:", x.numel())
    print("每个元素字节:", x.element_size())
    print("数据总字节 (nbytes):", x.nbytes)

    # 存储信息
    storage = x.untyped_storage()
    print("存储大小 (元素个数):", storage.size())
    print("数据指针 (内存地址):", storage.data_ptr())
    print("存储偏移量:", x.storage_offset())
    print("步长:", x.stride())
    print("是否连续:", x.is_contiguous())

    # 如果是 CUDA 张量，查看显存
    if x.is_cuda:
        print("GPU 显存占用:", torch.cuda.memory_allocated())

    y = x[0]
    # 可以看到x和y内存都是共享的
    print("is x pointer == y pointer", x.storage().data_ptr() == y.storage().data_ptr())


def test_reshape_tensor():
    '''
        view，transpose，contiguous，以及底层内存的共享，copy的探索

        1. view是free的， view是没有成本的，但是copy，contiguous，reshape是有memory和compute的成本的
        2. transpose是不会发成copy的，底层内存也丝毫不变，但是也不连续了
        '''
    a = torch.Tensor([[1, 2], [3, 4]])
    print("this is a", a)
    print(a.untyped_storage().data_ptr())
    # transpose只是修改了一维数组的多维访问方式，并没有修改底层内存。
    b = a.transpose(1, 0)
    print("this is b", b)
    print(b.untyped_storage().data_ptr())

    # cast成为C指针之后，访问底层内存，发现虽然b已经是a的transpose，但是内存地址和a一样，底层内存排布也没有因为transpose而改变
    c_arr = ctypes.cast(b.untyped_storage().data_ptr(), ctypes.POINTER(ctypes.c_float))
    for i in range(a.numel()):
        print(c_arr[i])

    # 如果修改b，则a也会被修改
    b[1][0] = 100
    print(a)

    print("is b is contiguous", b.is_contiguous())
    # 一旦不是contiguous的，就无法再继续view了

    # c = b.view(4)  # 这里会有runtime error
    c = a.view(4)  # 但是因为a是连续的，可以view。

    # 调用contiguous之后，b会返回一个copy后的tensor，申请了新的内存，因此新copy d和a不共享内存！
    d = b.contiguous()  # 这里contiguous不是原地的，是返回了一个新的tensor
    assert d.is_contiguous()
    assert d.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
    assert b.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()

    c_arr = ctypes.cast(d.untyped_storage().data_ptr(), ctypes.POINTER(ctypes.c_float))
    for i in range(d.numel()):
        print(c_arr[i])  # 底部的内存已经都变了，变成转置后的连续内存了

import numpy as np
import torch
import einops
from sympy.physics.vector.printing import params
from torch import nn
def tensor_shape_test():
    '''
    einops.rearrange: 一种通过字符串来表示向量维度变换的包
    '''
    a = torch.randn(3, 4, 5, 6)
    # 更换维度
    b = einops.rearrange(a, 'b h w c -> b c h w')
    print(b.shape)
    # 合并维度，用（）
    c = einops.rearrange(a, 'b h w c -> b (h w) c')
    print(c.shape)
    # 维度拆分
    d = einops.rearrange(c, 'b (h w) c -> b h w c', h=4, w=5)
    print(d.shape)
    #
    temp = einops.rearrange(a, 'b h w c -> b h (w c)')  # (3,4,30)
    result = einops.rearrange(temp, 'b h (new1 new2) -> b h new1 new2', new1=3, new2=10)
    print(result.shape)
    '''
    einops.reduce 用字符串的形式，显示的指示哪些维度被计算消除掉了
    '''
    t1 = torch.ones(3, 4, 5, 6)
    t2 = einops.reduce(t1, 'b h w c -> b h w', "sum")
    print(t2)
    # 可以使用通配符，注意通配符之间要有空格
    t3 = einops.reduce(t1, "... c -> ...", "sum")
    print(t3)

    '''
    torch.einsum: 一种省略了累加符号的表达形式
    '''
    a = torch.randn(3, 4, 5, 6)
    b = torch.randn(3, 4, 6, 5)
    # 表示 sum(a_ik * b_kj), k是自由的遍历的，i j是固定的。
    c = torch.einsum('... ik, ... kj -> ...ij', [a, b])
    print(c.shape)


def flopTest():
    '''
       ****************************  FLOPs的计算方法  *************************************

       结论：通常情况下，forward计算量是param_num *2, backward flops为param_num * 4
       1. multiple: x(B,D) y(D,K) FlOPs(x@y) = 2 * B*D*K (x[i][j]* y[j][k], 既每个ijk需要2次flops计算，因为一次乘法，一次加到sum上)
       通常情况下，其他的计算，都小于矩阵乘法的计算代价，因此一个模型的主要计算代价，还是由矩阵乘法所确定的

       2. 如果
       param:x(B，D),w1(D,D), w2(D,K)
       func:
       h1 = x @ w1;
       h2 = h1 @ w2;
       loss = h2.pow(2).mean()

       则forward：
       FLOPs: = (2*B*D*D)+(2*B*D*K)

       则backward
       Recall model: x--w1-->h1 -w2->h2 ->loss
       h1.grad = d loss/ d h1
       h2.grad = d loss / d h2
       w1.grad = d loss / d w1
       w2.grad = d loss/ d w2

       由于
       h2[i,k] = sum_j h1[i,j] * w2[j,k]
       w2.grad[j,k] =  sum_i (∂loss/∂h2[i,k]) * (∂h2[i,k]/∂w2[j,k])
       其中由于h2 = h1 @ w2 --> dh2/dw2 = h1
       dloss/dh2 =  h2.grad
       所以
       w2.grad[j,k] = sum_i h1[i,j] * h2.grad[i,k]。
       如上计算依然是矩阵乘法，因此：num_backward_flops += 2*B*D*k

       h1.grad[ij]= sum_k w2[ij]*h2[i,k]
       因此h1继续：num_backward_flops += 2*B*D*k

       This was for just w2 (D*K parameters).
       Can do it for w1 (D*D parameters) as well (though don'tneed x.grad).
       num backward flops += (2 + 2)	B * D * D	# @inspect num backward flops

       因此反向传播的flops的数量是正向的2倍

       因此一次step一次正向，一次反向，大概是parameter_num * 6 FLOPS的计算量
    '''

    pass

def test_module():
    '''
    **************************************** Module *********************************
    '''
    '''
    **************************************** 初始化 *********************************
    xvaier分布的原理：矩阵初始化后，通过计算后，要符合N(0, 1)分布
    '''
    x = nn.Parameter(torch.randn(100000))
    w = nn.Parameter(torch.randn(100000, 32))

    # 初始的时候，通常情况下 虽然
    print(x) # 0-1高斯分布
    print(w) # 0-1高斯分布
    print(x @ w) # 但是因为数量比较多，矩阵乘法累加之后就会特别多，导致数值爆炸！这会让梯度消失或者爆炸！

    # 需要把hidden weight除以根号下input dim number，就能归一化了
    # x和w符合 N(0,1)分布，那么x@w，符合N(0, 100000)分布，除以sqrt(100000)就符合N(0,1)分布了
    w = nn.Parameter(torch.randn(100000, 32))/np.sqrt(100000)
    print(x @ w)

    '''
    **************************************** optimizer *********************************
    '''
    from collections.abc import Iterable
    class AdaGrad(torch.optim.Optimizer):
        def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
            super(AdaGrad, self).__init__(params, dict(lr=lr))
        def step(self):
            for group in self.param_groups:  # param_groups 类型 list[dict[str, Any]]
                lr = group["lr"] #每个group中有很多参数，key是str类型
                for p in group["params"]:
                    # Optimizer state
                    state = self.state[p]  # state：存储优化器在更新过程中需要用到的中间变量，torch提供自定义的接口（如动量、方差等），其中g2需要存在state里
                    grad = p.grad.data
                    # Get squared gradients g2 = sum_{i<t} g i^2
                    g2 = state.get("g2",torch.zeros_like(grad))  #state中，新增g2成员
                    # Update optimizer state
                    g2 += torch.square(grad)  # 配置g2的值
                    state["g2"] = g2
                    # Update parameters
                    p.data -= lr * grad / torch.sqrt(g2 + 1e-5)  # 做好梯度下降


    # 新建一个model，然后使用刚刚初始化的optimizer进行梯度下降
    layer = nn.Linear(2,3, dtype = torch.float32)
    x = nn.Parameter(torch.randn(2, 2))
    y_pred = layer(x)
    optimizer = AdaGrad(layer.parameters())
    y = torch.Tensor([[1,2,3],[3,4,5]])
    loss = torch.nn.functional.mse_loss(input=y_pred, target=y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad() #最后完成grad之后要清零



def test_memory():
    '''
    等于 num_params + num_activations(激活函数后的结果)+num_grad(等于params）+num_optiminzer_state(这里等于params)
    '''
    pass
def test_MoE():
    '''
    ********************************* MOE *********************************
    '''
    '''
    什么是MoE
    MoE指的是：在FFN中，从全链接层，变成多个的FFN，在attention之后，选择其中一个的FFN，其余的不选了，而每一个expert的FFN和dense FFN参数大小是一样的
    优点：在相同的Flops，MoE的性能总是比dense FFN要好一些，收敛速度更快，这是scaling law所追求的，用更大的模型，而不是更多的训练
    代价：expert是需要更大的内存来存储的，模型架构更复杂一些
    并行化：对于mulit——expect天然就可以放到不同的卡上做并行计算
    缺陷：如何选择expert是非常难以训练和调整的，导致expert选择让模型非常的unstable
    
    routing function
    token chooses expert:每个token选择被分发到哪个expert那去（最主流的做法，梯度下降最快） topk of the column
    expert chooses token： 每个expert选择自己接受那几个topk token。 topk of the raw
    global routing via optimization: expert和tokens综合考虑，二维全局选择
    
    如何选择expert
    1. 我们可以增加expert的个数，但是不想增加参数，因此将每个expert的尺寸缩小，从而在param num不变的情况下，增加expert num，通常这样做性能会变好
    2. 可以搞几个shared expert，固定作为被选择的expert，用于处理一些公共的内容
    
    如何训练
    问题：gate（topK）本身不可导，那么如何进行训练呢？
    方法1：添加noise
    1. 添加一些noise：noise = standardNormal() * softplus(noisy_logits)，让探索和explanation之间取得平衡，缺点就是随机性导致下降效率低
    方法2：expert token balence
    1. 尽量让token在expert之间均匀一些，不要让某些expert不工作，也不要总让某些expert干全部的工作，尽量提高expert的利用率。
    
    问题：MOE参数大，如何避免overfitting
    方法：deepseek用更大量的数据解决overfitting的问题
    '''
    pass

def test_kernels_triton():
    '''
    ********************************* kernels_triton *********************************
    '''

    '''
    benchmark
    作用：性能分析要先建立benchmark，不能靠猜
    步骤：
    1. 先warm up：pytorch 首次运行时候，要先编译，发送gpu等，这些不是你想要测试的。
    2. synchronize：要让gpu和cpu同步。
    3. 计时并运行代码
    4. 同步，并记录ending时间
    5. 计算时间差
    
    
    torch profiling
    一种观察cpu和gpu在算子上的消耗占比，是一种比较粗的，可以看到cuda算子的消耗比例和时间的一种方法。
    
    NVida Nsight system
    英伟达一种更精细的查看GPU。CPU，memory使用情况的工具
    
    CUDA kernel
    一种通过cpp的超集CUDA编译器来写的并行代码，通过利用逻辑抽象的grid，block，thread等抽象对象进行编程，得到的cpp文件，和python融合
    在python中调用。
    
    triton
    triton的编程是以block作为视角的，没有thread视角
    而在cuda中，我们的编程是以thread视角，每次操作的是一个thread，因此要计算thread offset，
    但是在triton中，我们只要知道block size，我们会获取的是一个从 0~block_size-1 的数组，用这个offset数组作为操作对象来编程
    同时triton会进行内存上的优化，例如一次从DRAM中，读取4个或者更多的数据，避免频繁访问内存
    
    torch compile
    自动进行算子融合，内存优化等操作
    
    '''

    pass
if __name__ == '__main__':
    test_kernels_triton()
    pass





