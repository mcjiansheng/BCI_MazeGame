# 测试端任务说明：2026-11-15 采集与连接恢复修改的验证

以下内容直接交给测试电脑上的 Agent 执行。

---

你在 Windows 测试电脑的 `BCI_Mazegame` 仓库中工作，设备为 LK-Mini-EEG16（Wi-Fi，16 通道，250 Hz）。开发端在 2026-11-15 修改了命令行采集、BrainFlow 连接恢复和 CSP 模型输入校验，软件回归已在未安装 PyTorch、BrainFlow 且未连接设备的开发机通过。你的任务是完成完整回归和真机验证，并把结果写回文档。

## 开始前阅读

1. 根目录 `AGENTS.md`：文档写作规约，回填结果时遵循。
2. `doc/ACQUISITION_UPDATE_20261115.md`：第 1 节是修改内容，第 4 节是测试项 T1–T7 的命令、记录项和判据。
3. `doc/LK_CONNECTION_RECOVERY.md`：连接恢复流程、参数和 10 月 29 日的基线数值。

用 `git log -3 --stat` 和 `git status` 确认当前代码包含本次修改：`src/bci_maze/lk_mini/recovery.py` 中存在 `UNRESPONSIVE_SHUTDOWN_SECONDS`，`scripts/maintenance/analyze_transport_timing.py` 存在。缺少时停止并告知操作者同步代码。

## 执行顺序

按 T1 → T2 → T3 → T4 → T5 → T6 → T7 进行，命令照抄 `doc/ACQUISITION_UPDATE_20261115.md` 第 4 节，输出目录统一在 `outputs/acquisition_20261115/`。

- **T1、T2 无需设备，先做。** T1 出现失败时先定位：属于本次修改引入的失败，记录测试名、断言和回溯，交回开发端，后续真机项照常进行；属于环境问题（缺依赖、路径），修复环境后重跑。
- **T3 起需要设备。** 开始前用 `.\bci-mi.cmd check --backend brainflow --duration 30` 确认能收数，并关闭厂商 GUI 等占用设备的程序。
- **T4 需要操作者断电和上电，T5 需要操作者拖动窗口，T6 需要受试者佩戴并填写实际参考与偏置位置。** 到这些步骤时向操作者说明要做的动作和时刻，等待其确认后启动命令。受试者编号、佩戴状态、参考与偏置位置向操作者询问，使用其给出的值。
- **T7 取决于 OpenBCI GUI 是否可用。** 不可用时记录“未执行”及原因。

每项结束后立刻从输出文件读取第 4 节列出的数值，核对判据，再进入下一项。脚本返回非零退出码时先读报告中的 `validation_failures` 和恢复事件，按该项的判据判断，T4 的 `validation_passed` 为假属于预期。

## 需要交回开发端的情形

- T3 的 `worker_exited` 事件带 `terminated`，或清理耗时达到 2 秒：报告两次清理耗时的数值。
- T5 在设备未断电、未停流的条件下 `failures` 或 `gaps` 大于 0：附上恢复事件列表和 `timing.json`。
- T6 中 `sequence_gap` 事件之后 `attempts` 增加、或跨越该位置的试次被保留：附上该 NPZ 的 `recovery_events`、`trials` 和 `discarded_trials`。
- T2 的长段实际采样率与 250 Hz 的相对偏差超过 0.05%：报告各段数值。
- T7 以时间戳错误结束：附上终端输出。
- T1 中 11 月 5 日之后保存的 `.joblib` 模型加载失败：附上文件名和异常。

这些情形只做记录和报告，代码修改由开发端处理。

## 结果回填

1. 在 `doc/ACQUISITION_UPDATE_20261115.md` 第 6 节按 T1–T7 分小节写入：执行条件（佩戴状态、恢复配置、时长）、读取到的数值、对应判据的结论、输出文件路径。未执行的项写明原因。
2. 更新 `doc/LK_CONNECTION_RECOVERY.md` 末尾“2026-11-15 修改的验证状态”一节，用实测数值替换“由测试端执行并回填”的表述，写法参照同文件“当前验证状态”的表格。
3. 原始脑电、NPZ、连接报告和日志留在 `outputs/acquisition_20261115/` 与 `data/recordings/`，这两处由 `.gitignore` 排除。

## 工作边界

- 本任务修改的文件限于上述两份文档的指定小节。`src/`、`scripts/`、`tests/` 保持原样。
- 提交和推送按操作者当次的指示进行。
- `doc/比赛准备/20260922_表达修订/` 下的 Word 与 PPT 已冻结，保持不动。
- 历史数值（10 月 29 日、10 月 31 日）引用时带日期，与本次实测分开写。

## 完成时向操作者汇报

一段话说明 T1–T7 各自的结论，列出需要交回开发端的事项及对应文件路径。
