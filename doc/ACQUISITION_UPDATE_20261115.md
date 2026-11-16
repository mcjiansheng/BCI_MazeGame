# 2026-11-15 采集与连接恢复修改说明

本次修改针对 `8feb6bb` 之后代码审查确认的问题，范围是 LK-Mini-EEG16 的命令行采集、BrainFlow 连接恢复、CSP 模型输入校验和相关文档。修改在开发机完成软件回归，真机验证由测试端执行，步骤见第 4 节，测试端任务说明见 [TEST_HANDOFF_PROMPT_20261115.md](TEST_HANDOFF_PROMPT_20261115.md)。

## 1. 修改内容

### 1.1 命令行采集的试次时间对齐

`scripts/collect_lk_mi.py` 用“提示时刻已收到的样本数”作为任务片段起点。Wi-Fi 短暂停顿且事后补齐时，这个起点指向停顿开始前的样本。开发机用模拟数据源复现：提示前 1 秒开始停顿 1.5 秒，原程序接受该试次，保存的片段覆盖采集时间 1.99–5.99 秒，提示对应的区间为 3.00–7.00 秒。

修改后的行为：

- `ContinuousRecorder.fresh` 表示最近一批样本到达距今不超过 0.5 秒，阈值为 `recording.STREAM_FRESHNESS_SECONDS`，控制台子实验使用同一常量。
- 每次提示前的等待条件增加“数据新鲜”。
- 任务提示结束、进入“开始运动想象”之前再次检查。数据不新鲜或处于恢复状态时，试次以 `stale_stream_before_imagery` 写入 `discarded_trials`，本次想象阶段不显示，直接进入下一次提示前的等待。
- 每个完整试次和被丢弃试次保存 `cue_sample_age`（提示时刻最近一批样本的龄，单位秒）；`configuration.freshness_limit_seconds` 记录阈值。

### 1.2 读数合并

`RecoveringBrainFlowSource.read()` 原先每次只取工作进程的一条消息，并在消息滞后超过无数据阈值时重建会话。开发机用真实子进程和管道复现：每条消息 2 个样本、主程序每轮耗时 20 ms 时，运行 5 秒后正常连接被判定断流；每轮 10 ms 时滞后在 30 秒内升到 1.7 秒。

修改后的行为：

- 一次读数取回已送达的全部消息（上限 256 条），同一数据段内合并为一个数据块。
- 无数据判定只使用主程序收到数据的时刻，原“消息滞后”判定删除。
- 同样条件复测：每轮 20 ms 时最大滞后 0.02 秒，30 秒内重建 0 次；主程序暂停 5 秒后一次补齐，重建 0 次。

### 1.3 包序号跳变分段

10 月 31 日的 136 次重建触发中有 21 次原因是包序号不连续，此时数据流仍在。同批记录里重建过程自身有 38 次以初始化写入失败或建连超时结束。

修改后的行为：

- `BrainFlowSource` 在跳变处把数据分到新的数据段，样本时钟在新段重新定位，会话保持。一次读数内部出现跳变时按跳变位置拆成多个数据块。
- `RecoveringBrainFlowSource` 收到新段后递增 `segment_id`，登记 `sequence_gap` 事件，`recovery_stats.sequence_gaps` 累计次数，连接状态保持 `streaming`。
- 10 秒内第 3 次跳变抛出 `EEGTransportError`，按原流程重建会话。常量为 `source.SEQUENCE_GAP_LIMIT` 和 `source.SEQUENCE_GAP_WINDOW_SECONDS`。
- 录制、在线分类、控制台监测沿用已有的换段处理：丢弃跨段试次，清空滑窗和平滑历史。

### 1.4 设备无应答时的清理时限

工作进程退出时依次请求设备停止数据流和释放会话，每次请求最长等待 `--device-timeout`（标准 5 秒）。设备无应答时，主程序先等满 `--shutdown-timeout`（标准 4 秒）再终止工作进程；10 月 31 日记录了 33 次这样的终止。

修改后的行为：

- 由“连续无数据”或“建连超时”触发的清理，等待上限为 `min(shutdown_timeout, 2 秒)`，常量为 `recovery.UNRESPONSIVE_SHUTDOWN_SECONDS`。其余原因仍使用 `shutdown_timeout`。
- 每次清理结束登记 `worker_exited` 事件，`reason` 形如 `cleanup took 1.234 s`，被终止时附 `; terminated`。

2 秒是开发机设定的初值，依据是 10 月 29 日停流测试中“检测到断流至恢复首个有效块”为 5.47–5.50 秒。设备有应答时正常停止与释放的实际耗时由第 4 节测试 T3 测定，据此确认或调整该常量。

### 1.5 命令行恢复配置

控制台已有的“标准 / 快速”两套恢复时限移到 `lk_mini/cli.py` 的 `RECOVERY_PROFILES`，控制台从这里读取。`check`、`collect`、`online` 等命令行入口新增 `--recovery-profile standard|fast`；`--no-data-timeout` 等单项参数只覆盖所选配置中的对应值。

### 1.6 CSP 模型输入校验

`8feb6bb` 为减少一次有限值扫描，引入了 `_FilteredCSP` 子类、`EpochBandpass.fit_transform` 重写，以及 `MIModelBundle.predict_proba` 中按管线首步类型分支的判断。本次恢复为单一的 `_validate_epochs`：`EpochBandpass`、`BinaryCSP` 和模型入口各自完整校验输入。16 × 1000 的窗口上每次扫描耗时为微秒量级。

11 月 5 日至 15 日保存的 `.joblib` 模型在文件内以 `_FilteredCSP` 记录 CSP 阶段，`model.py` 保留同名别名指向 `BinaryCSP`。开发机用修改前代码训练并保存模型，用修改后代码加载，输出概率逐元素相等。

### 1.7 其余整理

- `collection.py` 新增 `TrialRejected`，采集循环只把它当作“本次尝试作废”。其他 `ValueError` 结束本场采集并写入 `capture_error`，已完成试次照常保存。
- 删除无调用方的 `EEGSource.is_recovering`、`EEGSource.stream_segment_id`；`recording.py`、`transport_log.py` 及采集、检查、在线、连接验证脚本直接读取 `EEGSource` 已定义的属性。
- README 第 8、27 行及“已知边界”两条按 AGENTS.md 的写作规约改写；`.gitignore` 增加 `.DS_Store` 和 `*.egg-info/`。仓库已跟踪的 `src/bci_maze_eeg.egg-info/` 需执行 `git rm -r --cached src/bci_maze_eeg.egg-info` 后提交。
- 新增 `scripts/maintenance/analyze_transport_timing.py`，从 NPZ 汇总到达批量、段内到达停顿、长段实际采样率、断流原因、清理耗时和任务起点样本龄。

## 2. 保持原状的部分

- `defer_stop()` 在临界区自身抛出异常时保留该异常，期间收到的停止请求由控制台的重发机制再次送达。这一行为由 `test_critical_operation_error_preserves_diagnostic` 固定。
- LSL 数据源未改动。时间戳重复或倒流时采集以 `ValueError` 结束；真实 OpenBCI GUI 数据流下是否出现这类时间戳，列为测试 T7。
- BrainFlow 样本时间戳按名义采样率推算。在线路口用它与本机时钟比较（`online_lk_mi.py` 的 `window_started` 过滤）；设备实际采样率与名义值的偏差由测试 T2 从已有记录测定，偏差超过 0.05% 时再安排按到达时间校正。

## 3. 开发机软件回归

环境为 Python 3.13、NumPy 2.5、SciPy 1.18、scikit-learn 1.9，未安装 PyTorch 和 BrainFlow，未连接设备。

- 采集、恢复、录制、控制台、子实验、CSP 模型及脚本相关测试：278 项通过，2 项跳过。`test_native_configuration_and_session_conflicts_fail_fast` 需要 BrainFlow，开发机未运行。
- 依赖 PyTorch 的测试文件（`test_models.py`、`test_online.py`、`test_training_utils.py`、`test_lk_mini_semhaf.py`、`test_preprocessing*.py`、`test_deployment_scripts.py`）开发机未运行。
- 新增测试 9 项：读数合并、跳变分段（数据源与恢复层各 1 项）、无应答清理时限、命令行恢复配置、陈旧数据丢弃试次、录制器新鲜度、非预期 `ValueError` 结束采集、传输时序汇总。
- `tests/test_semhaf_live_validation.py` 的假数据源补充了 `validates_timing` 属性。

## 4. 测试端验证

测试电脑为 Windows，采集环境 `.venv-mi`，研究环境 `.venv`。T1、T2 无需设备；T3–T6 需要 LK-Mini-EEG16，其中 T4 需要操作者断电和上电，T6 需要佩戴。各项输出放在 `outputs/acquisition_20261115/` 下的独立目录。

### T1 完整回归

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv-mi\Scripts\python.exe -m pytest -q tests/test_lk_mini_source.py tests/test_lk_mini_recovery.py tests/test_lk_mini_recording.py tests/test_lk_mini_collect_script.py tests/test_lk_mini_collection.py tests/test_experiment_collection.py tests/test_lk_mini_model.py tests/test_dashboard_backend.py tests/test_lk_connection_validation.py tests/test_transport_timing_analysis.py
```

记录通过、失败、跳过数量。`outputs/subject_models/` 下存在 11 月 5 日之后保存的 `.joblib` 模型时，逐个执行 `load_model_bundle` 并对一段形状匹配的随机输入调用 `predict_proba`，记录是否加载成功。

### T2 已有记录的传输时序

```powershell
.\.venv-mi\Scripts\python.exe scripts/maintenance/analyze_transport_timing.py data/recordings outputs/connection_20261029 --output outputs/acquisition_20261115/transport_baseline.json
```

报告下列数值：

- `arrival_batch_samples` 的中位数和 95 分位，对应每批到达的样本数。
- `in_segment_arrival_pauses` 各档次数和最大值，对应未触发重建、事后补齐的停顿。超过 0.5 秒的停顿次数说明 1.1 的检查在 10 月 31 日的条件下会作用多少次。
- `long_segment_rates` 中各段 `effective_rate_hz` 与 250 的相对偏差。
- `sample_age_at_task_start_seconds`，来自控制台子实验已保存的阶段记录。

### T3 设备有应答时的停流恢复

```powershell
.\.venv-mi\Scripts\python.exe scripts/validate_lk_connection.py --duration 120 --stop-stream-at 20,70 --wear-state unworn --output-dir outputs/acquisition_20261115/stream_stop
```

从 `connection_report.json` 的恢复事件读取两次 `worker_exited` 的 `cleanup took` 数值和是否带 `terminated`，以及 `fault_to_first_new_data_seconds`。判据：

- 两次清理均未被终止且耗时低于 2 秒：`UNRESPONSIVE_SHUTDOWN_SECONDS = 2.0` 成立。
- 出现 `terminated`：把清理耗时报告给开发端，常量按“实测正常清理耗时的最大值加 0.5 秒”调整后重测。
- 与 10 月 29 日的 8.48、8.50 秒（最后一帧至下一段首帧）比较恢复耗时。

### T4 设备无应答时的恢复

```powershell
.\.venv-mi\Scripts\python.exe scripts/validate_lk_connection.py --duration 180 --wear-state unworn --output-dir outputs/acquisition_20261115/power_cycle
```

操作者在约第 30 秒关闭采集盒电源，约第 60 秒重新开机。记录：断电后 `disconnected` 事件的时刻与原因、其后 `worker_exited` 的清理耗时（预期约 2 秒并带 `terminated`）、设备重新可达后首个 `recovered` 的时刻、`attempts` 总数，以及重新上电到恢复收数的间隔。脚本的 `validation_passed` 在本项会因样本覆盖率为假，本项以上述事件为准。

同一操作按快速配置的时限再做一次，追加参数：`--no-data-timeout 1.5 --shutdown-timeout 1.5 --device-timeout 2 --connect-timeout 8 --retry-delay 0.2 --max-retry-delay 1`，比较两组的恢复间隔。

### T5 带波形窗口的持续检查

```powershell
.\bci-mi.cmd check --backend brainflow --duration 300 --output outputs/acquisition_20261115/check_plot/capture.npz
```

运行期间操作者按住标题栏拖动波形窗口 3 次，每次持续 5 秒以上。结束后执行：

```powershell
.\.venv-mi\Scripts\python.exe scripts/maintenance/analyze_transport_timing.py outputs/acquisition_20261115/check_plot --output outputs/acquisition_20261115/check_plot/timing.json
```

判据：设备未断电、未停流的条件下 `recovery_stats` 的 `failures` 和 `gaps` 为 0，采样数与时长相符（约 250 × 有效秒数）。记录 `sequence_gaps`。

### T6 佩戴条件下的命令行采集

```powershell
.\bci-mi.cmd collect --subject S01 --session cli_freshness_20261115 --preset short --reference-location <实际参考位置> --bias-location <实际偏置位置>
```

采集结束后对输出 NPZ 运行 `analyze_transport_timing.py`。记录：完整试次数、`discarded_trials` 各 `reason` 的次数、全部 `cue_sample_age` 的中位数与最大值、`sequence_gaps`、`gaps`。`stale_stream_before_imagery` 的出现次数与 T2 中超过 0.5 秒的停顿频率相互印证。

采集过程中出现 `sequence_gap` 事件时，核对该事件前后 `segment_ids` 递增、跨越该位置的试次被丢弃、会话未重建（`attempts` 未增加）。真机无法主动注入序号跳变，本项依赖自然出现；整轮未出现时如实记录为 0 次。

### T7 LSL 时间戳（设备与 OpenBCI GUI 可用时执行）

OpenBCI GUI 以 LSL 输出 16 路时间序列，运行：

```powershell
.\bci-mi.cmd check --backend lsl --duration 120 --output outputs/acquisition_20261115/lsl/capture.npz
```

记录是否以时间戳错误结束、`segment_ids` 的段数。出现时间戳重复或倒流导致的终止时，把终端输出交给开发端，后续为 LSL 入口增加 `pylsl` 的去抖与单调化处理。

## 5. 结果回填

测试端把 T1–T7 的数值和结论写入本文件第 6 节，并更新 [LK_CONNECTION_RECOVERY.md](LK_CONNECTION_RECOVERY.md) 末尾“2026-11-15 修改的验证状态”一节。原始输出保留在 `outputs/acquisition_20261115/`，该目录按现有规则留在本地。

## 6. 真机验证记录

待测试端填写。
