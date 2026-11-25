# MI-VLN 项目周报 / Weekly Report

统计周期 / Reporting period　2026-11-14 至 2026-11-19

## 中文

### 真实导航与人工质检

在 HSSD 场景 `102344280` 完成 10 个基础任务的 middle 批量验证，覆盖目标替换、子目标插入与恢复、取消并停止。独立审计验收 60/60 个分支，其中复用 6 个、新跑 54 个。Oracle 完成 30 条更新任务，Ignore 有 30 次预期失败。8 段代表视频全部通过人工审核。

目标替换和子目标均采用强相关、弱相关、独立三档。三组强相关实例各生成两类任务，6 条案例的 12 个 Oracle/Ignore 分支全部通过导航可行性审计。两类任务各补齐 6 条弱相关、4 条独立标注，目前各有 13 条已验收案例。累计首包包含 **11 个基础任务、36 条介入案例、72 个运行分支**。Oracle 使用正确更新和几何信息，结果用于验证任务可行性和评分。

### 场景盘点与数据打包

盘点本地 168 个 HSSD 场景配置，165 个通过资产与标注文件检查。当前实验场景从配置起点确认 55 个可达实例，其中 53 个有类别标签，55 个均已生成近景。另有 77 个实例的身份映射待解决。独立打包的离线小样本包含 **7 条案例、14 个分支和 744 张 RGB**，逐步记录已核对文本、图像、动作及介入投递时序。

### 下周计划

1. 完成新增两组共 12 条强相关草案的指令审核及导航验收。第二组六条已完成文本预审。全部验收后，当前场景可从 36 条增至 48 条。
2. 扩充同前缀的弱相关及独立对照，分别核对介入到新目标和从子目标返回原目标的距离。按任务类型记录配额缺口，推进当前场景约 100 条案例的试采集。
3. 验证第二场景 `102344049` 的渲染、导航网格与目标可达性，为按场景划分的数据集准备独立场景。

## English

### Real Navigation and Human Review

Middle timing was validated on ten base tasks in HSSD scene `102344280`, covering goal replacement, subgoal insertion and resumption, and cancellation with immediate stopping. The independent audit accepted all 60 branches, including six reused runs and 54 new runs. Oracle completed all 30 updated tasks, and Ignore produced 30 expected failures. All eight representative videos passed human review.

Goal replacement and subgoal insertion are each stratified by strong, weak, and independent relations. Three strongly related object pairs yielded six cases across the two task types, with all 12 Oracle and Ignore branches passing the feasibility audit. Each task type now has three strong, six weak, and four independent cases. The first collection package contains **11 base tasks, 36 intervention cases, and 72 audited runs**. Oracle uses the correct private update and geometric information to validate feasibility and scoring.

### Scene Inventory and Data Packaging

Of 168 local HSSD scene configurations, 165 passed asset and annotation checks. In the current scene, 55 objects were reachable from the configured start under the sampling protocol, including 53 with category labels. Close-up images were generated for all 55, and instance mapping remains unresolved for 77 objects. A standalone offline sample contains **seven cases, 14 branches, and 744 RGB images**. Its step records were checked for alignment across text, images, actions, and intervention delivery.

### Plan for Next Week

1. Finish instruction review and navigation validation for 12 new strong cases across two groups. The six drafts in the second group have completed text pre-review. Acceptance of all 12 would increase the current scene total from 36 to 48.
2. Add weak and independent controls with shared prefixes, checking distances to the updated goal and back to the original goal after subgoal completion. Track quota gaps by task type toward approximately 100 pilot cases in the current scene.
3. Verify rendering, the navigation mesh, and target reachability in a second scene, `102344049`, to prepare a separate scene for dataset splits.

## 主要证据 / Key Artifacts

- 批量导航审计和视频审核 / Batch audit and video review · [audit.json](../outputs/hssd_v_middle_batch_audit_001/audit.json), [review.json](../outputs/hssd_v_middle_video_review_001/review.json)
- 强相关导航审计 / Strong case navigation audit · [audit.json](../outputs/hssd_strong_pilot_audit_001/audit.json)
- 数据包覆盖和小样本 / Collection coverage and mini sample · [coverage.json](../outputs/hssd_intervention_collection_001/coverage.json), [preview.md](../outputs/hssd_intervention_mini_001/preview.md)
- 场景盘点与可达性 / Scene inventory and reachability · [scene summary](../outputs/hssd_scene_inventory_001/summary.json), [reachability summary](../outputs/hssd_reachability_001/summary.json)
