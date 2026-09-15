# Sunburst 论文配图重画记录

完成日期：2026-09-16。渲染模型为用户指定的 `gpt-image-2.5-sunburst`，通过已配置的 OpenLux Image API 调用。使用 imagegen skill 自带 CLI 执行图像编辑请求；本轮没有用 Matplotlib、SVG、TikZ 或 Canvas 程序绘制论文图片。

## Skill 与流程

已检查 `paper-illustration`、`paper-figure` 和 `imagegen`。前者的 Gemini 默认模型、后者的 Matplotlib 默认渲染方式均由用户的明确要求覆盖。采用提示词规划 → 布局/科学逻辑检查 → Sunburst 出图 → 实际目视对照 → 针对性重画的流程。所有最终图都保存了原始参考、提示词和输出 SHA256。

## 最终图片

12 个 Figure 共 13 个图像文件，全部引用 `final/` 中的 Sunburst 输出。

| 图像 | 选用版本 | 视觉审查分数 |
|---|---:|---:|
| Teaser | v1 | 9.2 |
| 完整规划/适应流程 | v3 | 9.5 |
| 固定深度曲线 | v2 | 9.2 |
| Elite-cost traces | v1 | 9.0 |
| 初始成本与分配深度 | v1 | 9.0 |
| β 主图 | v1 | 9.2 |
| DINO-WM 曲线 | v1 | 9.3 |
| Checkpoint ladder | v2 | 9.2 |
| 三种部署选择 | v2 | 9.5 |
| Blind-spot 概念图 | v1 | 9.5 |
| 停止规则 Pareto | v1 | 9.0 |
| β 完整诊断图 | v1 | 9.1 |
| 归一化 β | v5 | 9.3 |

这些是实际视觉审查分数，不是模型自报分数，也不是像素级数值等同性证明。表格、JSON/CSV 和原始运行记录继续作为定量依据。

## 审查中纠正的问题

- Roles v1 将“少数配置有小增益”改成普遍提升；v2 恢复条件性表述、强惩罚可能有害、主停止规则 β=0 和概念图说明。
- Depth v1 改错 Reacher EFE-signal 的 X 标记；v2 恢复方法身份和环境颜色。
- Ladder v1 交换了两条 β 条件的曲线身份；v2 从原始图重新编辑，恢复原 blue=β0、green=β−10 以及对应 stars。
- Pipeline 紧凑版的 “Next observation” 一度出现拼写错误；v3 修复并逐箭头复核。
- 归一化 β 的模型输出反复误画重叠误差条。最终采用四个环境分面，保留全部 28 个均值点，将原 baseline mean±population SD 以精确数值标注：90.00±2.83%、88.40±4.96%、63.33±4.99%、72.00±5.89%。未使用错误的图形误差条，图注明确记录这一呈现方式变更。

## 数字和论文

24 个既有数值审计文件逐字节保持不变，哈希见 `NUMERICAL_ARTIFACTS_UNCHANGED.json`。核对完整 β 数据时，补全了文字中遗漏的两个 Cube 正对比：β=-20/-10 的 +1.44/+1.88 pp；全部 Holm-positive 对比共五个。没有重跑实验或改动原始数据。

正文保留 9 页、参考文献从第 10 页开始、全文 26 页。为容纳新流程图，压缩了重复的解释性文字，保留公式和限定条件。13 个图片路径全部切换到 Sunburst 最终输出，新增了图像生成来源说明。

原定量审计仍代表重画前的源文件版本；重画前的正文/附录源码快照位于 `audit/sunburst_source_before_*.tex`。本次视觉审查不把未完成的历史附录证据审计升级成通过。

## 文件

- `gallery.html`：全部新图与原始参考对照。
- `final/*.png`：论文实际使用的 13 个图像。
- `prompts/`：初稿和修订提示词、统计证据 JSON。
- `CONCEPT_REVIEW.md`、`STAT_AUDITED_REVIEW.md`、`STAT_LEGACY_REVIEW.md`：实际逐图审查。
- `manifest.json`：选用版本、尺寸、输入/输出哈希、审查状态。
- `FINAL_VERIFICATION.json`：编译、分页和 PDF 哈希。

失败候选和执行日志保留于本地及本次归档；公开源文件包含最终图、原始参考和提示词。所有新图像像素来自 Sunburst；本地代码只做接口调用、保存、检查和 LaTeX/PDF 处理。
