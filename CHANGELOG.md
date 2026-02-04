# Changelog

## [2.1.0] - 2026-01-31

### 三层架构重构
- **新增**：明确的三层调用顺序（底层参数→上层负载→中层电气→底层更新）
- **新增**：每个 ODE 时刻完整的闭环计算流程

### 负载层升级
- **变更**：CPU/GPU 从幂律模型改为占空比模型 `P = P_lo + d*(P_hi - P_lo)`
- **新增**：GPS→CPU 耦合 `d_comp_eff = clip(d_comp + k*g*f_loc, 0, 1)`
- **新增**：GPS→网络耦合 `u_tx_eff = clip(u_tx + k_assist*w, 0, 1)`
- **新增**：网络→GPS 耦合 `λ_start = λ_0*g + λ_int*x + λ_env*(1-sky)`
- **新增**：GPS acquisition 状态机 `dw/dt = λ*(1-w) - w/τ_fix`
- **新增**：峰值功率计算 `P_peak`（占空比取高态）

### 电气层升级
- **新增**：SOP 限功率策略，处理判别式 < 0
  - `P_max_math = V_th²/(4R0)`
  - `P_max_V = V_cut * max(0, (V_th - V_cut)/R0)`
  - `P_use = min(P_req, P_cap)`
- **变更**：Vcut 事件使用 `V_peak` 而非 `V_avg`

### 底层升级
- **变更**：热源从 `I²R` 扩展为 `I²R + η*P_use`
- **可选模块**：动态老化 ODE
  - `dΔQ/dt`：日历老化 + 循环老化
  - `dΔR/dt`：日历老化 + 循环老化
  - `dτ/dt = 1`
  - 使用 `φ(τ) = 1/(2√(τ+τ₀))` 产生 √t 形态

### 输出增强
- **新增**：CSV 包含 P_req_avg, P_use_avg, P_req_peak, P_use_peak
- **新增**：功率分解各分项 P0, P_scr, P_comp, P_net, P_gps, P_bg
- **新增**：stack plot 可视化

### 测试增强
- **新增**：`test_power_identity_avg` - 功率守恒验证
- **新增**：`test_sop_capping` - SOP 限功率验证
- **新增**：`test_gps_w_dynamics` - GPS 状态机验证
- **新增**：`test_clip_bounds` - 边界裁剪验证

---

## [2.0.0] - 2026-01-30 (之前版本)

### 主要功能
- Thevenin 1RC 等效电路
- 恒功率自洽求解
- 网络 tail energy 建模
- 4 场景仿真
- 蒙特卡洛不确定性分析

### 已知问题（v2.1 已修复）
- 幂律负载模型可辨识性差
- GPS 无状态机
- Vcut 用平均功率可能漏检
- 判别式 < 0 直接崩溃
