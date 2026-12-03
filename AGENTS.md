# LeRobot 中文资料阅读与维护约定

1. 从 README 的双语阅读路径进入，再按注册表中的核心问题、主题及适用边界选择正文。
2. 为每份主文档保留稳定的 LR-NNN 编号和真实路径。注册表维护双语标题、类型、原证据日期、收录日期、2–3 条证据标签摘要与关联编号。
3. [FACT] 表示可核查的来源事实。[AUTHOR_REPORT] 保留报告归属与条件。[LOCAL_RESULT] 须注明实际测试范围。[PROPOSAL] 和 [DISCUSSION] 分别表示待验证建议与分析。原始证据日期未明确时保留 null。
4. 修改注册表后运行 `python3 scripts/build_reading_index.py`，再运行 `python3 scripts/build_reading_index.py --check`。在同一次提交中保存正文、注册表和生成索引。

The JSON registry is canonical for navigation. Keep source attribution and the scope of any reported result. The consistency check verifies index generation.
