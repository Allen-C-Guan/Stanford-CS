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

def test_scaling_law():
    '''
    ************************ scaling law ****************************
    '''
    '''
    scaling law的作用：是用来更好的选择超参数！（lr，model size， data size，batch size等）
    
    data scaling law
    data scaling law指的是：在数据规模前期增长，loss不会显著变小，但当达到一定大之后，随着数据的增加，loss和data set的大小的对数成正比， 
    但当数据大到一定程度后loss也就不持续下降了。（sigmad shape）
    
    data size和loss的比例：根据log数学公式得到，如果logx和y是线性关系，则x和y是多项式关系。而如果x的error服从正态分布，则x和y的斜率应该是1，
    但实际实现证明却小于1
    
    几何原因：高维空间极其空旷，为了填满空间需要指数级的数据。   
    统计原因：在高维空间中，用有限的数据点进行函数估计（学习）的统计效率极低，导致性能随数据增加的提升速度非常慢（幂律指数很小）。
    
    model scaling law:
    对于固定的计算预算（FLOPs），模型参数的数量（N）和训练数据的数量（D）应该同等比例地放大。
    在数据充足的前提下，模型越大，潜力越大。但这条路的尽头是算力瓶颈和边际递减效应，并且它必须与 Data Scaling Law 携手并进才有效。
    
    deep和width的比例关系，决定了如何scaling，其也是影响loss的关键指标，width/deep比例与loss的关系也是先降后升的关系
    
    batch size， learning rate在scaling law中的使用：
    batch size的选择： batch size对loss收敛的影响，为屋顶形状，起初的，随着batch size增加，loss收敛较快，batch size增加到一定
    值后，收敛速度不在增加。
    这是因为noise scale的原因，只要一个batch size大到可以让noise scale在当前batch中，服从正态分布，那么在梯度求解的过程中，noise可以
    被过滤掉。既增加batch size，可以减少noise的干扰。
    
    learning rate与scaling law结合发现：随着model变大，最佳learning rate的大小在减少，既，模型越小，lr应该越大，反之亦然
    
    结论：模型越大，问题越复杂，noise越大，batch size应该越大，lr应该越小。
    
    chinchilla：
    由google工程师实验得到的数据，既通常情况下，每个parameter需要20个token来训练。既data size = 20 * param_num
    '''
    pass

def test_inference():
    '''
    ******************************* inference ********************************
    '''
    '''
    metrics：
    TTFT：收到第一个 Token 的时间
    Latency：每 Token 耗时	
    Throughput：单位时间处理量（请求/Token）

    intensity
    intensity = FLOPS/byte_transfer 既计算量，除以需要传入GPU的数据的总量，这个值约定于B，既batch size！
    如果对于一个硬件而言，intensity为x的话，accelerator intensity = FLOPS_per_second/memory_bandwidth。既每秒可以计算的最大值，除以每秒可以传入GPU的数据的量
    如果你的训练或者推理中，intensity > accelerator intensity，说明计算时瓶颈，反之传输是瓶颈。

    我们通常希望计算成为瓶颈，既intensity > accelerator intensity说明是好事，反之是坏事。
    intensity太小说明，你每传入一次数据，只进行少量的计算，这肯定会让transfer成为瓶颈。


    KV Cache
    由于KV矩阵每次在推理的过程中，大量的前缀是重复计算的，
    例如：当输入是I的时候，KV是由I组成的，当输入是I have的时候，kV是由I have组成的。
    因此KV可以通过增量计算来得到：kv_new = kv + delta(new_token)。
    因此KV的计算是可以被缓存下来而避免计算的，这就是kv cache。

    推理步骤：
    1. prefill：输入的token encode to vector，这部分是可以并行化的，因为用户的输入是一次性发来的一句完整的话的，token可以一次性
    的全部进入到你的模型中，从而并行化计算。
    2. generation：这部分必须是串行的，效率极低，预测出来的token是一个一个生成的，必须要前面的生成了，后面才能被预测出来。
    推理的过程中，其实intensity的随着预测出来的token的个数增加而动态增加的，和计算不同，不是一个定值。

    针对MLP层而言：
    推理的intensity == B*T
    prefill：要想增加intensity，T（输入的序列长度）越大越好，B（batch size）越大越好，这很容易
    generation：intensity = B，当T=1时，因为预测的结果总是要从长度为1开始，此时只能增加batch size。也就是用户的并发数量

    针对attention而言：
    intensity == (S*T)/(S+T)
    prefill而言S=T，因此prefill_intensity = S/2，S一般都比较大
    generation而言：T = 1时，intensity=S/(S+1) 约定于1。这很差。比MLP还差的多。且和B的大小无关！这说明增加Batch size并不会
    改变attention的intensity。

    Attention如此差的原因是：MLP在不同的batch种，其parameter是一致的！一次ready MLP parameter，可以反复用在无数的batch data中
    但是QKV不行：每个sequence有属于自己的QKV矩阵，每增加一次seq，也同时增加一个QKV矩阵的读写，永远等比例增加，因此增加batch不会增加intensity

    small batch size；latency友好，throughput不友好，big batch size反过来。


    如何减少KV Cache
    在推理的过程中，有瓶颈的几乎永远是内存读写，因此KV Cache就成为推理的瓶颈，如何减少KV Cache的大小，就成了优化速度的关键

    方法1：GQA：group query attention
    既：原始的QKV矩阵个数是1：1：1的关系，但是GQA，将KV矩阵数量减少，既多个Q对应一个KV矩阵，这样就减少了KV cache

    方法2：MLA： multi head latency attention
    既：将KV矩阵，压缩到低维度C上去，从而让缓存只缓存低维度C，而不缓存大尺寸矩阵KV，通过增加信息密度，从而在不丢失信息的情况下，
    减少KV cache

    方法3：cross layer attention
    既：不同层之间的KV cache是共享的，这样就减少了KV cache的数量


    quantization:推理的时候，减少精度，从而提高效率，例如：float64变成int8
    Key idea: reduce the precision of numbers
    Less memory means lower latency/throughput (since inference is memory-limited) Also requires fewer FLOPs
    Of course we have to worry about accuracy...

    我们还可以从简化model下手：
    例如将model中不太重要的layer在推理的时候删掉，当然这对于准确性是有很大的影响的。

    我们还可以使用Speculative Sampling：
    用小模型做草稿，用大模型做验证：小模型疯狂快速向前预测，预测了k个新token之后，k个新token放到大模型中forward计算下概率，如果大模型
    输出的概率比小模型的大，则说明大模型认可小模型的，则该token予以采纳，否则小模型从该位置后重新预测。
    这样做的好处是，对于大模型而言，大模型是check而不是predict，check可以并行化。

    vLLM：paged attention

    '''
    pass
def parallelism():
    '''
    ********************************** 并行化 ******************************************
    '''

    '''
    *********************************  data parallelism  *********************************
    
    Naive data parallelism:
    1. 每台机器持有模型的一个副本。
    2. 将当前 mini-batch（大小 B）切分到 M 台机器上。
    3. 每台机器用自己分到的子集进行前向和反向传播，得到局部梯度。 
    4. 通过通信（如 All-Reduce 操作）在所有机器之间交换梯度，并计算全局平均梯度。
    5. 每台机器用这个平均梯度更新本地模型参数。
    6. 重复下一轮迭代
    
    Naive 弊端：需要把param和optimizer中和grad相关参数（grad，states（二阶导数等，动量等））copy很多遍！，通常情况下，optimizer占比内存大于params。
    这内存不友好。
    
    zeRO Stage1：按需复制optimizer内存，几乎没有成本
    既然optimizer的内存占的多，那么optimizer的内存是否可以切片保存？且通信成本没有增加。
    区别：
    Naive DP：每个管理员（GPU）都自己买一套书放在桌上（显存），每人拿一套修订意见（梯度），然后互相核对意见后，各自修订自己的全套书。
    结果就是每张桌子上都堆满了书和修订草稿。
    ZeRO Stage1：（FSDP）
    分工：管理员们商量好，A只负责修订A-K卷，B只负责修订L-Z卷。但为了方便查找，每人桌上还是先放一套完整的小字版（FP16参数）。
    收集意见：大家拿到读者反馈（梯度）后，通过传阅（通信），把属于A-K卷的反馈集中给A，属于L-Z卷的反馈集中给B。
    修订：A拿出自己保管的精装修订版（FP32权重）和历次修订记录（优化器状态），只修改A-K卷。B只修改L-Z卷。此时，两套精装版（FP32）分别只更新了一半。
    汇总：A复印一份自己修订好的A-K卷给B，B复印一份自己修订好的L-Z卷给A。这样，两人桌上又都有了完整的、最新的百科全书，供下一轮查阅（前向传播）。
    
    zeRO stage3：将optimizer state, grad, param 全部切片，均分到每个GPU上，通信代价约为1.5倍
    核心思想：通信先行，用计算去“掩盖”通信，每次计算开始前，数据已经提前准备好了。
    在通讯获得全量数据后，更新梯度，随后将与自己无关的数据，立即丢掉，腾出内存。
    
    
    
    model parallelism
    将model拆分成小部分，每个GPU上放model不同的部分
    
    layer wise parallel: 每个层放到一个GPU上，forward的时候GPU正向通信，backward的是，GPU反向通信
    缺陷：GPU之间是几乎串行的，利用率太低了
    
    pipeline parallelism
    将一个大的batch拆分成数个小的mini-batch，每次每个GPU（每个layer）不是全部算完一个大的batch在传递给下一个GPU（layer），而是完成一个小的
    mini batch，就向下传递到下个GPU上去。然后自己去计算下个mini batch。
    优点：1. bubble小了很多，通信和计算的掩盖做的更好一些 2. 内存少 3. 通信比较小
    
    进一步优化pipeline的手段：
    可以将一些相对独立的计算，没有依赖的计算，rearrange下，去填充bubble，从而让bubble变少。
    
    Model parallel along the width axes
    把矩阵乘法中，A @ B中，A横着拆成小块，B数着拆成小块，小块计算，最后累加，从而实现并行化
    优点：相比pipeline parallel，还是简单很多，只关心超大矩阵的计算的拆分位置和最后的拼接位置即可。
    缺点：通信太多了，如果并行化太多了，效率会下降
    
    
    activation parallelism：activation指的是forward传播过程中，神经元经过计算后输出的值
    当seq非常大的时候，内存肯定吃不消，这时候需要某种管理activation memory的办法，避免内存消耗没了
    
    
    这个经验法则提供了一个从“装得下模型”到“用满所有GPU”的扩展路径：
        1. 先用模型并行（张量、流水线）或ZeRO-3解决内存不足问题。
        2. 再用数据并行和梯度累积提升训练吞吐量。
    '''

    pass

def scaling_law_2(): # lecture 11
    '''
    ***************************************** scaling law *********************************************************
    '''
    '''
    可预测性： 工程师可以在训练小模型时，精确预测出如果扩大 100 倍规模，模型性能会提升多少。这有助于在真正投入巨资训练前进行决策。
    资源分配： 它明确指出了算力应该同时分配给扩大模型和增加数据，而不是只堆参数。
    规模仍有效，但有前提： 缩放定律并没有否定“大模型”的价值，而是指出了“大模型 + 大数据”的必要性。今天的模型（如 Llama 3）都是遵循
    Chinchilla 法则，在高达 15 万亿 tokens 的数据上训练的。
    '''
    pass

def test_evaluation():
    '''
    ****************************************** evaluation ***********************************************
    '''
    '''
    perplexity（困惑度）
    定义：预测真值的概率，真值对应的概率越高，说明困惑度越低，说明模型性能越好
    方法：通过完形填空的方式，让LLM填写空着的词。 
    
    benchmarks
    方法1：MMLU(Massive multitask language understanding):要衡量一个模型是否真正"智能"，不能只看它在单一任务上的表现，
    而要看它在横跨多个领域的众多任务上的表现。
    
    全部为四选一单项选择题（部分需多步推理）。
    
    方法2：GPQA：graduate-level google-proof Q&A:
    相较于MMLU都是一些基础的，不同level的，来自网络的问题，GPQA是PhD level的高难度问题，且无法google到的问题。
    
    方法3：Humanity's Last Exam
    
    方法4：开放式的问题
    开放问题如何评价好坏？当前一种手段是，客户提出prompt的时候，两个匿名模型给出答案，让客户选择哪个更好。
    
    '''
    pass

def test_data():
    '''
    ***************************** data ********************************
    '''
    '''
    data具有长尾效应，存在大量数据很冷门，样本很少，但是种类很多。因此虽然单个冷门事件不重要，但是加起来却很重要
    
    pretraining:
    
    '''
if __name__ == '__main__':
    test_kernels_triton()
    pass





