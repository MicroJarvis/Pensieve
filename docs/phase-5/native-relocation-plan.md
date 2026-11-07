# S13.1：relocation decision plan

`plan_relocation` 接收 S12 score/dead 输入，按原版 donor weight 和 dead destination
规则生成 source→destination 配对，并预先计算 split budget。它复用已验证的 CPU
weighted sampling，保持 live positive donors、dead destinations、cap、max relocate
和 oversize 统计的边界检查；取消与预算错误不发布 plan。

该 API 只产生 staged decision plan，不复制 means/quats/scales/opacity/SH、Adam
moments、counter 或量化状态，因此不宣称 relocation/growth 已完成。后续 S13.2/15
负责全状态迁移、generation 发布和失败回滚。focused `native_relocation_plan`
测试 **2/2** 通过。
