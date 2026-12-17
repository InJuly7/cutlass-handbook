/* demo-meta
{
  "id": "cutlass.numeric.quaternion",
  "learned": false,
  "title": "Quaternion · 验证四元数的分量顺序和非交换乘法",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Quaternion": "验证四元数的分量顺序和非交换乘法"
  },
  "knowledge_points": [
    "构造纯虚基 i 与 j。验证 i×j 产生 +k，交换顺序得到 −k。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/quaternion.h>

int main() {
    cutlass::Quaternion<float> i(1.f,0.f,0.f,0.f);
    cutlass::Quaternion<float> j(0.f,1.f,0.f,0.f);
    const auto ij=i*j;
    const auto ji=j*i;
    assert(ij.x()==0.f && ij.y()==0.f && ij.z()==1.f && ij.w()==0.f);
    assert(ji.z()==-1.f && ji.w()==0.f);
}
