/* demo-meta
{
  "id": "cutlass.conv.group_mode",
  "learned": false,
  "title": "cutlass::conv::GroupMode · 标识 CTA 如何覆盖卷积分组",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::GroupMode": "选择一个 CTA 计算至多一组，或让一个 CTA 处理多组。"
  },
  "knowledge_points": [
    "kSingleGroup 与 kMultipleGroup 代表不同的 CTA 分工。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/conv/convolution.h>
int main() {
    using Group = cutlass::conv::GroupMode;
    constexpr auto one_group = Group::kSingleGroup;
    constexpr auto several_groups = Group::kMultipleGroup;
    static_assert(one_group != several_groups);
    static_assert(Group::kNone != one_group);
}
