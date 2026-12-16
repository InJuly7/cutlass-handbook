/* demo-meta
{
  "id": "cute.mla.stages",
  "learned": false,
  "title": "转置 KV 并保留流水线槽位",
  "standard": "c++17",
  "section": "cute/mla",
  "kind": "host",
  "tags": [
    "flashinfer",
    "stages"
  ],
  "knowledge_points": [
    "composition 把 (通道,token,stage) 坐标映射回原存储",
    "比较两个 stage 的全部偏移, 检查跨槽别名"
  ],
  "prerequisites": [
    "cute.layout.transpose",
    "cutlass.pipeline.bytes"
  ],
  "references": [
    "https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L286-L300"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    // 原始逻辑次序为 token, channel, stage. 用非方阵暴露轴顺序错误.
    auto kv = make_layout(make_shape(_4{}, _8{}, _2{}),
                          make_stride(_8{}, _1{}, _32{}));
    auto trans = make_layout(make_shape(_8{}, _4{}, _2{}),
                             make_stride(_4{}, _1{}, _32{}));
    auto view = composition(kv, trans);
    for (int s = 0; s < 2; ++s)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < 4; ++t)
                assert(view(c,t,s) == kv(t,c,s));
}
