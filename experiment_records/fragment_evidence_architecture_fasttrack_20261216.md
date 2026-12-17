# 联合架构设计稿（历史备选，非当前执行方案）

日期：2026-12-16。此文件恢复原链接，供比较设计方向。当前执行方案以 `fragment_structured_evidence_stage_plan_20261216.md` 为准；模块内方法见 `fragment_branch_inplace_revision_20261216.md`。

## 原设计想法

原设计借鉴 SIRIUS 的全局碎片候选选择、ICEBERG 的碎裂图，以及 FRIGID 的定点结构修复，提出独立的 `FragmentHypothesis → ExplanationSet → MappingHypothesis → EdgeConstraint` 通路。一条生成链选择一套跨峰解释，并以该解释驱动局部结构修复。它倾向于在现有四模块外增加全谱解释选择层，且将“完整解释”作为中心对象。

## 与当前方案的区别

当前方案仍按“峰间关系 → 四槽局部图 → 原子映射 → 扩散修正器”运行，允许替换每一步的算法、监督、训练方法和模块间数据结构；无需引入独立全谱解释搜索器、碎裂树或新生成范式。两者都关心候选歧义、完整映射和证据来源，区别在于这些能力放在现有四步内部，还是另建一层全谱解释系统。

原设计不是已验证更有效的方案，也不作为当前任务的实施依据。文献来源：SIRIUS <https://bio.informatik.uni-jena.de/wp-content/uploads/2020/12/SIRIUS4_book_chapter_preprint-2.pdf>；ICEBERG <https://arxiv.org/abs/2304.13136>；FRIGID <https://proceedings.mlr.press/v306/bohde26a.html>。
