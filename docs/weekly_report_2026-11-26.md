# MI-VLN 项目周报 / Weekly Report

统计周期 / Reporting period　2026-11-20 至 2026-11-26

## 中文

### 本周进展

1. **跨场景采集。** 首个 HSSD 场景 `102344280` 达到 100 条介入案例的试采配额，第二场景 `102344049` 已验收 21 条。随后在两个新场景各采集 7 条，覆盖目标替换、子目标插入与恢复、取消并停止。新增 28 条执行分支通过审计，14 条 Oracle 成功，14 条 Ignore 按预期失败。合并后的试采包包含 **4 个场景、37 个基础任务、135 条介入案例、270 条执行记录**。
2. **自动采集与介入时机。** 将资产检查、可达实例盘点、RGB 近景生成、导航执行和审计串联成单场景与全场景入口，支持中断续跑。新增按原目标参考路线累计移动距离的 **25%、50%、75%** 投递介入的选项，三档独立统计。早晚两档的真实场景配对验证待完成。
3. **全场景试采。** 本地 168 个场景中有 165 个资产完整。截至 11 月 26 日 19:25，已尝试 96 个场景，63 个完整通过、8 个部分通过、25 个失败，另有 69 个待处理。共验收 **197 条未审核试采案例**，独立存放，供后续筛选。

### 下周计划

1. 继续运行剩余 69 个场景，按场景准备、候选质量和导航结果归类失败，优先复跑可修复的场景。
2. 人工抽查新场景的目标近景、指令指代和关联性。补充不同起点和原目标，为按场景划分训练、验证和测试集做准备。
3. 在相同基础任务上验证早、中、晚配对，核对实际投递步和 Oracle/Ignore 结果，为后续与重启基线的对照准备样本。

## English

### This Week’s Progress

1. **Multi-scene collection.** The first HSSD scene, `102344280`, reached its pilot quota of 100 intervention cases. The second, `102344049`, had 21 accepted cases. Two additional scenes contributed seven cases each across goal replacement, subgoal insertion and resumption, and cancellation with immediate stopping. All 28 new branches passed the audit, with 14 Oracle successes and 14 expected Ignore failures. The merged pilot contains **4 scenes, 37 base tasks, 135 intervention cases, and 270 execution records**.
2. **Automated collection and intervention timing.** Single-scene and resumable batch workflows now cover asset checks, reachable-instance inventory, RGB close-ups, execution, and audit. Interventions can be delivered at **25%, 50%, or 75%** of the cumulative distance along the reference route to the original goal. Coverage is tracked separately by timing. Paired early and late validation in real scenes remains pending.
3. **Batch pilot across local scenes.** Assets were complete for 165 of the 168 local scenes. As of 19:25 on November 26, 96 scenes had been attempted, with 63 fully accepted, 8 partially accepted, 25 failed, and 69 pending. The **197 accepted pilot cases** are stored separately pending human review.

### Next Week’s Plan

1. Continue with the remaining 69 scenes. Group failures by scene preparation, candidate quality, and navigation outcome, then retry recoverable cases first.
2. Sample new scenes for human review of target close-ups, instruction references, and relatedness labels. Add varied starts and original goals to prepare scene-disjoint training, validation, and test splits.
3. Validate paired early, middle, and late interventions on the same base tasks. Check actual delivery steps and Oracle/Ignore outcomes to prepare cases for comparison with a restart baseline.

## 主要证据 / Key Artifacts

- [双场景覆盖统计 / Two-scene collection coverage](../outputs/hssd_intervention_collection_003/coverage.json)
- [四场景试采覆盖统计 / Four-scene pilot coverage](../outputs/hssd_intervention_collection_multiscene_pilot_001/coverage.json)
- [全场景试采进度 / All-scene pilot progress](../outputs/hssd_all_scenes_pilot_001/summary.json)
