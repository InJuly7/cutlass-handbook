/* demo-meta
{
  "id": "cutlass.reference.tensor_for_each_device",
  "learned": false,
  "title": "cutlass::reference::device::TensorForEach · 遍历 GPU 张量的逻辑坐标",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::device::TensorForEach": "遍历 GPU 张量的逻辑坐标"
  },
  "knowledge_points": [
    "为 4×8 张量安排一个 warp。回调把每个二维坐标编码到独立槽位，主机逐项核对。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/device/tensor_foreach.h>

struct Write {
    struct Params { int* output; };
    Params params;
    CUTLASS_DEVICE explicit Write(Params args):params(args) {}
    CUTLASS_DEVICE void operator()(cutlass::Coord<2> coord) {
        params.output[8*coord[0]+coord[1]]=10*coord[0]+coord[1];
    }
};

int main() {
    int* values;
    auto code=cudaMallocManaged(&values,32*sizeof(int));
    assert(code==cudaSuccess);
    cutlass::Coord<2> shape;
    shape[0]=4;
    shape[1]=8;
    cutlass::reference::device::TensorForEach<Write,2,Write::Params> apply(shape,{values},1,32);
    code=cudaDeviceSynchronize();
    assert(code==cudaSuccess);
    for (int row=0;row<4;++row)
        for (int col=0;col<8;++col) assert(values[8*row+col]==10*row+col);
    code=cudaFree(values); assert(code==cudaSuccess);
}
