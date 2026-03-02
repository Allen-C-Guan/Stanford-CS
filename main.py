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



if __name__ == '__main__':
    test_reshape_tensor()


