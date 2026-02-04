# 智能手机电池放电模型 v2.1

**2026 MCM Problem A: Modeling Smartphone Battery Drain**

基于物理的连续时间 ODE 模型，采用三层架构：负载层 → 电气层 → 底层(SOC/热/老化)。

---

## 1. 模型概述

### 1.1 核心特性
- **连续时间 ODE**：使用 `scipy.integrate.solve_ivp` 求解
- **Thevenin 1RC 等效电路**：OCV + R0 + RC极化
- **恒功率自洽**：P = V × I，二次方程求解电流
- **峰值 Vcut 检查**：用峰值功率判断提前关机
- **SOP 限功率**：处理判别式 < 0 的功率不可供给问题
- **网络 Tail Energy**：RRC 状态机建模
- **GPS 状态机**：acquisition/tracking + 机制耦合
- **可选老化模块**：ΔQ, ΔR, τ 动态演化

### 1.2 状态变量

**基础模式 (5 状态)**:
```
y = [q, v_p, T, x, w]
```
- `q`: SOC ∈ [0, 1]
- `v_p`: RC极化电压 (V)
- `T`: 电池温度 (K)
- `x`: 网络 tail 状态 ∈ [0, 1]
- `w`: GPS acquisition 状态 ∈ [0, 1]

**老化模式 (8 状态)**:
```
y = [q, v_p, T, x, w, ΔQ, ΔR, τ]
```
- `ΔQ`: 容量损失 (Ah)
- `ΔR`: 内阻增长 (Ω)
- `τ`: 日历时间状态 (s)

---

## 2. 三层架构

```
┌─────────────────────────────────────────────────────────────┐
│                    每个 ODE 评估时刻 t                        │
├─────────────────────────────────────────────────────────────┤
│ (1) 底层提供参数                                              │
│     Q_max(t) = Q_0 - ΔQ(t)                                  │
│     R_0(t) = R_{0,base}(q,T) + ΔR(t)                        │
├─────────────────────────────────────────────────────────────┤
│ (2) 上层负载模型                                              │
│     输入: 场景函数 + 状态 (x, w)                              │
│     输出: P_avg(t), P_peak(t), 功率分解                       │
├─────────────────────────────────────────────────────────────┤
│ (3) 中层电气模型                                              │
│     用 P_avg 驱动: 恒功率自洽 → I_avg, V_avg                  │
│     事件检查用 P_peak → I_peak, V_peak                       │
│     SOP 限功率: P_use = min(P_req, P_cap)                   │
├─────────────────────────────────────────────────────────────┤
│ (4) 底层状态更新                                              │
│     dq/dt, dv_p/dt, dT/dt, dx/dt, dw/dt                    │
│     (可选) dΔQ/dt, dΔR/dt, dτ/dt                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 方程组

### 3.1 上层：负载模型

**总功率（平均）**:
$$P_{avg} = P_0 + P_{scr} + P_{comp} + P_{net} + P_{gps} + P_{bg} + P_{spk}$$

**屏幕**:
$$P_{scr} = P_{scr,0} + k_{scr} \cdot b(t), \quad b \in [0,1]$$

**计算（CPU/GPU）**:
$$P_{comp} = P_{lo} + d_{comp,eff}(t) \cdot (P_{hi} - P_{lo})$$
$$d_{comp,eff} = \text{clip}(d_{comp}(t) + k_{gps \to cpu} \cdot g(t) \cdot f_{loc}(t), 0, 1)$$

**网络（含 Tail）**:
$$u_{tx,eff} = \text{clip}(u_{tx}(t) + k_{assist} \cdot w, 0, 1)$$
$$\frac{dx}{dt} = \frac{u_{tx,eff} - x}{\tau_{tail}}$$
$$P_{net} = P_{idle}(m) + (P_{hi}(m) - P_{idle}(m)) \cdot x$$

**GPS（状态机 + 耦合）**:
$$d_{gps} = \text{clip}(f_{loc}/f_{ref}, 0, 1)$$
$$P_{trk}(d_{gps}) = P_{trk,base} + d_{gps} \cdot (P_{trk,1Hz} - P_{trk,base})$$
$$\frac{dw}{dt} = \lambda_{start}(t) \cdot (1-w) - \frac{w}{\tau_{fix}}$$
$$\lambda_{start}(t) = \lambda_0 \cdot g(t) + \lambda_{int} \cdot x + \lambda_{env} \cdot (1-sky)$$
$$P_{gps} = g(t) \cdot [P_{trk}(d_{gps}) + (P_{acq} - P_{trk}(d_{gps})) \cdot w]$$

**后台**:
$$P_{bg} = P_{bg,lo} + d_{bg}(t) \cdot (P_{bg,hi} - P_{bg,lo})$$

**扬声器（外放）**:
$$P_{spk}(t) = u_{spk}(t) \cdot P_{spk,75dB@15cm}$$

其中 $u_{spk}(t) \in \{0, 1\}$ 是扬声器开关。详见 [Speaker Power Assumption](#speaker-power-assumption)。

**峰值功率（用于 Vcut 检查）**:
$$P_{peak} = P_0 + P_{scr} + P_{comp,hi} + P_{net,peak} + P_{gps,peak} + P_{bg,hi} + P_{spk}$$

### 3.2 中层：电气模型

**OCV**:
$$E = OCV(q)$$

**端电压**:
$$V = E - I \cdot R_0 - v_p$$

**极化动力学**:
$$\frac{dv_p}{dt} = -\frac{v_p}{R_1 C_1} + \frac{I}{C_1}$$

**恒功率自洽**:
$$R_0 I^2 - (E - v_p) I + P = 0$$
$$I = \frac{(E - v_p) - \sqrt{(E - v_p)^2 - 4 R_0 P}}{2 R_0}$$

**SOP 限功率**:
$$V_{th} = E - v_p$$
$$P_{max,math} = \frac{V_{th}^2}{4 R_0}$$
$$I_{max,V} = \max(0, \frac{V_{th} - V_{cut}}{R_0})$$
$$P_{max,V} = V_{cut} \cdot I_{max,V}$$
$$P_{cap} = \min(P_{max,math}, P_{max,V})$$
$$P_{use} = \min(P_{req}, P_{cap})$$

### 3.3 底层：SOC、热、老化

**SOC**:
$$\frac{dq}{dt} = -\frac{I_{avg}}{Q_{max}(t)}$$

**热模型**:
$$C_{th} \frac{dT}{dt} = I_{avg}^2 R_0 + \eta |P_{use}| - h(T - T_{amb})$$

**可选老化**:
$$\frac{d\tau}{dt} = 1$$
$$\frac{d(\Delta Q)}{dt} = k_{cal} e^{-E_{cal}/(RT)} f_q(q) \phi(\tau) + k_{cyc} e^{-E_{cyc}/(RT)} |I|^{\gamma}$$
$$\frac{d(\Delta R)}{dt} = k_{R,cal} e^{-E_R/(RT)} f_q(q) \phi(\tau) + k_{R,cyc} e^{-E_{R2}/(RT)} |I|^{\gamma_R}$$

其中 $\phi(\tau) = \frac{1}{2\sqrt{\tau + \tau_0}}$

---

## 4. v1 → v2.1 变更点

| # | 项目 | v1 | v2.1 | 动机 |
|---|------|-----|------|------|
| 1 | 负载层 | 幂律曲线 P=k·u^α | 占空比模型 P_lo + d·(P_hi-P_lo) | 可辨识性：两段功率+占空比更易从外部测量 |
| 2 | GPS | 简单 P=k·g(t) | 状态机 w(t) + duty-cycle + 耦合 | 反映 acquisition/tracking 差异 |
| 3 | GPS→CPU | 无 | d_comp_eff = d + k·g·f_loc | 机制耦合：定位需要额外计算 |
| 4 | GPS→网络 | 无 | u_tx_eff = u + k·w | A-GNSS 辅助定位需要网络 |
| 5 | 网络→GPS | 无 | λ_start = λ_0·g + λ_int·x + λ_env·(1-sky) | 网络辅助加速搜星 |
| 6 | Vcut 检查 | 用 P_avg | 用 P_peak | 避免"平均功率正常但峰值关机"的误判 |
| 7 | SOP 限功率 | 判别式<0 直接终止 | P_use = min(P_req, P_cap) | 模拟降频/限功率而非崩溃 |
| 8 | 老化 | 静态 SOH 缩放 | 动态 ODE: ΔQ, ΔR, τ | 可预测长期演化 |
| 9 | 老化结构 | 容量+内阻单一s(t) | ΔQ 与 ΔR 分离 | 更贴近物理："容量衰减"与"功率衰减"不同步 |
| 10 | 输出 | 仅 P_avg | P_avg + P_peak + 分项 | 便于 stack plot 与敏感性分析 |
| 11 | 事件 | q_min 或 V_avg < V_cut | V_peak < V_cut 或 q_min | 峰值更保守 |
| 12 | 热源 | I²R | I²R + η·P_use | 包含负载发热 |

---

## 5. 关键设计动机

### 5.1 峰值 Vcut 动机
用户经常遇到"电量还有10%但突然关机"。这是因为平均功率不大，但瞬时峰值（如 burst 下载、GPU 渲染）导致电压骤降触发保护。v2.1 用 P_peak 做事件检查，更贴近真实行为。

### 5.2 SOP 限功率动机
当需求功率过大（判别式 < 0）时，直接终止仿真不合理。真实系统会触发功率限制（降频、降亮度），用户体验为"卡顿"而非"关机"。v2.1 计算可供最大功率 P_cap，取 min(P_req, P_cap)。

### 5.3 可辨识性策略
当缺少内部测量数据时：
- 使用两段功率 (P_lo, P_hi) + 占空比，而非连续幂律曲线
- 占空比可从 CPU 利用率、帧率等外部指标估计
- 网络 tail 时间常数 τ_tail 可从功耗 profile 拐点识别
- GPS 参数可从芯片 datasheet (如 u-blox) 获取典型值

---

## 6. 使用方法

### 6.1 安装依赖
```bash
pip install -r requirements.txt
```

### 6.2 一键运行全部分析
```bash
# 标准模式（仿真 + 敏感性 + 蒙特卡洛 + 图表）
python run_all.py

# 快速模式（仅场景仿真）
python run_all.py --quick

# 完整模式（含数据审计 + 模型校准）
python run_all.py --full

# 带老化模块
python run_all.py --aging --mc-samples 200

# 单独运行审计或校准
python run_all.py --audit
python run_all.py --calibrate
```

### 6.3 单场景仿真
```bash
# 单场景
python simulate.py --scenario navigation --mode 4G

# 启用老化
python simulate.py --scenario gaming --enable-aging

# 所有场景
python simulate.py --all
```

### 6.4 敏感性分析
```bash
python analysis.py
```

### 6.5 蒙特卡洛
```bash
python monte_carlo.py --samples 200 --scenario gaming
```

### 6.6 数据审计（需要 MCM2026 数据集）
```bash
python data_audit.py
```

### 6.7 模型校准（需要 MCM2026 数据集）
```bash
python calibrate.py
```

### 6.8 运行测试
```bash
pytest tests/ -v
```

---

## 7. 输出文件

### 7.1 CSV 字段
```
t, q, V_avg, V_peak, I_avg, I_peak, T, x, w,
P_req_avg, P_use_avg, P_req_peak, P_use_peak,
P0, P_scr, P_comp, P_net, P_gps, P_bg
[, dQ, dR, tau]  # 若启用老化
```

### 7.2 校准输出（calibrated/）
- `battery_params.json`: 校准后的电池参数（Q_nom, V_cut, OCV 曲线等）
- `load_params.json`: 校准后的负载参数（功率参数）
- `validation.json`: 校准验证结果

### 7.3 报告输出（reports/）
- `data_audit_report.md`: 数据审计报告
- `data_audit_report.json`: 数据审计 JSON

### 7.4 图表（plots/）
- `*_timeseries.png`: SOC/V/I/T/P 时间序列
- `*_power_stack.png`: 功率分解堆叠图
- `tte_comparison.png`: 场景 TTE 对比
- `mc_dist_*.png`: 蒙特卡洛 TTE 分布直方图
- `sensitivity_*.png`: 敏感性分析图

---

## 8. 参考文献

1. Chen, M., & Rincon-Mora, G. A. (2006). Accurate electrical battery model...
2. Birkl, C. R., et al. (2017). Degradation diagnostics for lithium ion cells.
3. Pathak, A., et al. (2012). Fine-grained power modeling for smartphones... (Tail energy)
4. u-blox GPS Application Notes (GPS power consumption)

---

## 9. Speaker Power Assumption

### 9.1 工程简化假设

扬声器功耗模块采用固定功率假设，以保持参数可辨识性：

| 参数 | 值 | 说明 |
|------|-----|------|
| 声学口径 | 75 dB SPL | 中等音量外放 |
| 测量距离 | 15 cm | 近场口径（手机相关研究常见距离） |
| **固定功率** | **0.06 W** | `P_spk_75db_15cm` |

### 9.2 模型公式

$$P_{spk}(t) = u_{spk}(t) \cdot P_{spk,75dB@15cm}$$

其中：
- $u_{spk}(t) \in \{0, 1\}$：扬声器开关
- $P_{spk,75dB@15cm} = 0.06 \text{ W}$：固定功率常数

### 9.3 场景默认规则

| 场景类型 | 扬声器状态 | 说明 |
|----------|-----------|------|
| **standby** | 关闭 (u_spk=0) | 待机无声音输出 |
| **social** | 关闭 (u_spk=0) | 社交场景（耳机/静音） |
| video | 开启 (u_spk=1) | 视频外放 |
| navigation | 开启 (u_spk=1) | 语音导航 |
| gaming | 开启 (u_spk=1) | 游戏音效 |

### 9.4 设计动机

1. **参数可辨识性**：把"功放+音频链路固定开销"吸收到固定功率里，避免引入不可辨识参数（如扬声器效率、音量-功率非线性等）
2. **缺乏实测数据**：在没有详细音频功耗测量的情况下，固定功率是保守且合理的工程简化
3. **快速评估**：可以直接对比"外放 vs 静音"对 TTE 的影响

### 9.5 输出字段

CSV 结果文件包含以下扬声器相关字段：
- `P_spk`：扬声器功率 (W)
- `u_spk`：扬声器开关状态 {0, 1}

---

## 许可证

MIT License - 仅供 MCM 2026 学术使用
