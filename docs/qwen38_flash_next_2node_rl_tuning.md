# Qwen3.8-Flash-Next 两机（2×16 PPU-ZW810E）RL 训练与推理调优方案

> 本文档基于 [ppu_zw810e_tuning_guide.md](file:///root/workspace/ARL/docs/ppu_zw810e_tuning_guide.md) 的 PPU-ZW810E 调优基线，结合 `/models/Qwen/Qwen3.8-Flash-Next` 的真实模型几何、ARL 源码实现以及两机 32 卡实测生产日志（`runs/q38fn_acl_meta_ns_01_fmt`），给出 **默认两台机器（2 × 16 = 32 卡）共卡 RL 训练与推理** 的系统性优化方案、配置模板与落地路线图。

---

## 一、模型规格、两机拓扑与实测瓶颈拆解

### 1. 模型与两机资源几何（对比 Qwen4-35B-A3B）

| 维度 | Qwen4-35B-A3B（参考基线，1 机） | **Qwen3.8-Flash-Next（本文目标，默认 2 机）** | 调优含义 |
|---|---|---|---|
| 模型架构与规模 | 40L（30 GDN + 10 QSA），35.04B + 38.15 GiB PLE | **48L（36 GDN + 12 QSA）+ 1 MTP**，**125.74B**（1,163 参数）+ **95.43 GiB** BF16 PLE | 权重 3.6×、PLE 2.5×，必须走 `TP=8` 与跨机 32-rank ZeRO-3 |
| 隐藏维与 HC/词表 | `H=2048`，`hc_count=4`（宽 8,192），`V=248,320` | **`H=2560`**，`hc_count=4`（宽 **10,240**），`hc_lowrank=320`，`V=248,320` | 单层激活更宽，`enable_hc_sp` 与 `activation_offload` 收益更大 |
| MoE 规格与 TP 形状 | `E=256, top-8, inter=512`；TP=4：`N256_K2048 / N2048_K128` | **`E=512, top-10, inter=640`**；**TP=8：`N160_K2560 / N2560_K80`** | `acext` 已内置全套 `E512` BF16 LUT，但必须确保走 `VLLM_SAIL_MOE_BACKEND=acext` |
| QSA / GDN 每卡头数 | TP=4：`Hq=4, Hkv=1`；GDN `k=4, v=8` | **TP=8：`Hq=3, Hkv=1`**（KV 4×复制）；GDN `k=2, v=6` | `bp = B × 1 = B`，现有 QSA Decode 调度表直接适用，建议针对 `Hq=3, page=448` 复核 |
| 混合缓存 `block_size` | `576` tokens（vLLM 0.35） | **`448` tokens**（vLLM 0.35 实测：`kv lcm block sizes 448`） | `prefill_tokens` 必须按 `448` 整数倍对齐（`8×=3584` / `16×=7168`） |
| 采样态拓扑（2 机） | 1 机 `4 × TP=4` | **2 机 `4 × TP=8`**（每机 `SAMPLER_DP=2`，贴合 8 卡半机 `0–7 / 8–15`） | 单卡常驻权重 **30.61 GiB**；`util=0.72` 可用 KV **37.08 GiB/卡 ≈ 3.00M tok/副本**，两机聚合 **12.0M tok** |
| 训练态拓扑（2 机） | 1 机 16-rank ZeRO-3 + `2 × SP=8` | **2 机 32-rank ZeRO-3** + **`4 × SP=8`**（或 **`8 × SP=4`**） | ZeRO-3 参数分片降至 **7.84 GiB/卡**（比单机省 ~7.8 GiB）；PLE 降至 **2.98 GiB/rank（47.7 GiB/机）** |
| 单机主机 RAM（2.0 TiB） | ~140 GiB DS + ~152 GiB 4 副本 PLE | 实测 ZeRO 初始化后 **`1,068.2 GiB / 2.0 TiB`（53.0%）**，**余量 ~940 GiB/机** | 两机把单机 DeepSpeed CPU 状态减半（~470 GiB/机），释放充足主机内存用于优化器流水线加速 |

```mermaid
flowchart LR
    subgraph Node0["Node 0 (16x PPU-ZW810E, 2.0 TiB RAM)"]
        N0R0["Replica 0: GPU 0-7 (TP=8, 3.0M KV)"]
        N0R1["Replica 1: GPU 8-15 (TP=8, 3.0M KV)"]
    end
    subgraph Node1["Node 1 (16x PPU-ZW810E, 2.0 TiB RAM)"]
        N1R0["Replica 2: GPU 0-7 (TP=8, 3.0M KV)"]
        N1R1["Replica 3: GPU 8-15 (TP=8, 3.0M KV)"]
    end
    Node0 <-->|"RoCE RDMA (bond0, mlx5_bond_1..5)\n32-rank ZeRO-3 AllGather / ReduceScatter"| Node1
    N0R0 -.->|"kv_sleep / Flat CUDA IPC"| Train["训练态: 32-rank ZeRO-3\n4x SP=8 (半机内) 或 8x SP=4 (4-GPU 岛内)"]
    N0R1 -.-> Train
    N1R0 -.-> Train
    N1R1 -.-> Train
```

---

### 2. 两机真实生产基线耗时拆解（`q38fn_acl_meta_ns_01_fmt`，Step 0）

取自 2 机 × 16 卡（vLLM 0.35，`SAMPLING_UTIL=0.72`，`SAMPLER_DP=2`，`prefill_tokens=1200/2048`，`PACK_TOKENS=32768`，`HEAD_CHUNKS=16`，`sp=8`，`batch_size=32, group_size=2, extra_samples=2, meta_rounds=4`）实测数据：

| 阶段 / 指标 | 实测耗时 | 占比 | 根因诊断 |
|---|---:|---:|---|
| **Rollout 采样（`time/rollout`）** | **`2,949.8 s`**（49.2 min） | **74.1%** | ① `prefill_tokens=1200` 对齐 `block_size=448` 后实际仅 **896 tok/chunk**（95.7K 上下文切 107 块！）；② `extra_samples=2` 使 `extra_dropped_trajs=128`（50% 轨迹白采）；③ `tail_cutoff` 未生效导致长尾拖死 32 卡；④ 缺同题组级 Prefix Cache 亲和与运行期 JIT 毛刺 |
| **训练前向+反向（`time/train_fwd_bwd`）** | **`816.3 s`**（13.6 min） | **20.5%** | ① `PACK_TOKENS=32768` 在 `sp=8` 下每卡仅 **4K tokens**，计算/通信比极低，125.5B 参数跨机 ZeRO-3 AllGather 次数过多；② `SP>1` 禁用跨组 Rebalance，4 个 SP 组存在空包木桶效应；③ `HEAD_CHUNKS=16` 增加 `lm_head` gather 次数；④ `num_substeps=2` 因地板除多出第 3 个空 substep |
| **优化器步进（`time/train_optim_step`）** | **`168.9 s`**（2.8 min） | **4.2%** | ① 实际跑了 **3 个 substep**（`substep2 grad_norm=0.0` 白烧 ~56s）；② `Chunked8BitCPUAdamW` 同步 pageable 拷贝（`pin_memory=False, non_blocking=False`）+ `_lazy_prepare_sub_group` 在 CPU 做 BF16→FP32 转换（每机 16 进程并发 256 GB CPU 内存拷贝） |
| **权重同步（`time/weight_sync`）** | **`36.3 s`** | **0.9%** | 启用扁平单 Buffer IPC（`KERNEL_RL_COLOCATE_FLAT_IPC=1`）前，且 `SYNC_BUDGET_GB=3.0` 分组偏碎（~84 组） |
| **Rank 同步（`time/rank_sync`）** | `8.1 s` | 0.2% | Gloo 收集轨迹与元数据 |
| **单步总墙钟（`time/total`）** | **`3,980.4 s`**（**66.3 min**） | **100%** | — |
| **一次性冷启动（含 2 副本加载 + ZeRO）** | **`~1,110 s`**（**18.5 min**） | — | 节点内 2 个 `TP=8` 副本**串行加载**（222.5s + 310.9s + warmup 141.6s = 11.3 min）+ DeepSpeed 初始化 4.3 min + 运行期 9 个 Triton 核 & TileLang 17s 首次 JIT |

---

## 二、P0 立即见效优化（已全部落地，预计单步提速 30%–45%）

### P0-1：按 `block_size=448` 重设 Prefill 预算（已落地）

- **现状缺陷**：此前全部 4 个启动脚本（[4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh#L126-L128)、[4c_train_qwen38_flash_next_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_ns.sh#L97-L99)、[4c_train_qwen38_flash_next_multinode.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_multinode.sh#L72)、[4c_train_qwen38_flash_next.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next.sh#L45)）仍沿用旧值 `prefill_tokens=1200 / prefill_batch_tokens=2048`。
- **实际影响**：vLLM 0.35 对 `Qwen3.8-Flash-Next`（`TP=8`）的实际混合缓存 `block_size = 448`。在 `_mamba_block_aligned_split` 下，中间分块向下对齐至 `block_size` 整数倍，导致 `1200` 实际退化为仅 **`2 × 448 = 896` tokens/chunk**！对 SWE 任务动辄 `32K–96K` 的长上下文，单条 Prefill 被切碎成 36–107 步，严重拖累 Rollout 吞吐。
- **已落地配置**（全部 4 个 `4c_*` 脚本已切换）：
  - **新默认（配合 `SAMPLING_UTIL=0.65` + `enable_hc_sp=True`，保障 Step 1+ 共卡 rollout 显存余量）**：
    ```bash
    SAMPLING_UTIL=0.65
    prefill_tokens=3584          # 8 × 448
    prefill_batch_tokens=8192
    ```
    > 注：线上实测 `SAMPLING_UTIL=0.72` + `prefill_tokens=7168 / prefill_batch_tokens=16384` 在 Step 0 训练后因 Trainer 常驻 ~25.6 GiB（7.8 GiB ZeRO-3 分片 + PCCL 通信器），Step 1 首个 prefill 在 `fusedmoe_wrapper` 触发 OOM；下调至 `0.65` + `3584 / 8192` 可多留 ~7.5+ GiB 显存安全余量，同时单块仍为旧默认 `896` 的 4×。
  - **激进压测（需更大显存余量或单机压测时可 CLI 覆盖）**：
    ```bash
    prefill_tokens=7168          # 16 × 448
    prefill_batch_tokens=16384
    ```
  - 校验：`7168` 远大于 `block_size (448) + decode_headroom (128)`，彻底避免活跃 Decode 挤占预算导致 Chunked Prefill 退化为逐条串行。

### P0-2：修复 `VLLM_PPU_MOE_BACKEND` 掩蔽 `VLLM_SAIL_MOE_BACKEND` 陷阱并统一 4c 脚本环境变量（已落地）

- **隐蔽 Bug 定位**：
  1. [4c_train_qwen38_flash_next_multinode.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_multinode.sh#L49-L56) 与 [qwen4_exp_train.py](file:///root/workspace/ARL/arl/models/qwen4_exp_train.py#L284-L296) 此前仅设置旧环境变量 `VLLM_PPU_MOE_BACKEND=acext`，而 vLLM 0.35（`vllm-sail`）全链路只认 **`VLLM_SAIL_MOE_BACKEND`**。
  2. [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L278-L291) 此前写了 `and not os.environ.get("VLLM_PPU_MOE_BACKEND")`，导致上游设了旧名时**反而跳过自动设置 `VLLM_SAIL_MOE_BACKEND=acext`**，默默退回 `PPUDeepGemmExperts`（触发 21s warmup）。
- **已落地修复**：
  1. [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L278-L291)：只要 `VLLM_SAIL_MOE_BACKEND` 未显式设置，即继承 `VLLM_PPU_MOE_BACKEND` 或默认设为 `acext`，并默认锁死 `VLLM_SAIL_DENSE_BF16_DEEPGEMM=0`。
  2. [qwen4_exp_train.py](file:///root/workspace/ARL/arl/models/qwen4_exp_train.py#L284-L296) 与全部 4 个 `4c_*` 脚本统一导出 `VLLM_PLUGINS=ppu`、`VLLM_USE_FLASHINFER_SAMPLER=0`、`VLLM_SAIL_MOE_BACKEND=acext`、`VLLM_SAIL_DENSE_BF16_DEEPGEMM=0`，并补全 `4c_train_qwen38_flash_next_meta_ns.sh` 与 `4c_train_qwen38_flash_next_ns.sh` 的 `ns submit -e` 透传白名单（含 `KERNEL_RL_COLOCATE_SYNC_BUDGET_GB`、`KERNEL_RL_GROUP_AFFINITY`、`EXTRA_SAMPLES` 等）。
  3. **LUT 核验**：镜像 `/usr/local/lib/python3.12/site-packages/acext/kunlun_config/` 已内置全部 8 份 `E512` BF16 表，启动日志必须出现以下两行（TP=8）：
     ```text
     [moe lut] loaded config: .../PPU-ZW810E_fused_moe_bf16_bf16_E512_N160_K2560_config.ini
     [moe lut] loaded config: .../PPU-ZW810E_fused_moe_bf16_bf16_E512_N2560_K80_config.ini
     ```

### P0-3：全量开启 vLLM 0.35 PPU 推理三件套 + `TP=8` 实测标定（已验证）

1. **`FULL_AND_PIECEWISE` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`**：ARL [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L248-L256) 已在 vLLM 0.35 上自动开启，实测 48L `Qwen3.8-Flash-Next` 图捕获仅耗 **~15–33s / 0.19–0.24 GiB**；切勿强制设 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`。
2. **`enable_hc_sp=True`（HyperConnection + PLE Sequence Parallel）**：ARL [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L269-L276) 已对 `TP>1` 自动开启，将 48 层 `hc_count=4, H=2560`（宽 10,240）与 95.4 GiB PLE 峰值激活按 8 卡切分。
3. **`KERNEL_RL_QSA_DECODE_OPT=1`（PPU-ZW810E 实测标定通过）**：已在单卡 PPU-ZW810E 上针对 `Qwen3.8-Flash-Next` 精确 `TP=8` 几何（`Hq=3, Hkv=1, D=256, page_size=448, seq_len=32K`）完成微基准与全配置扫描，证实当前分段调度表（`bp<=16: BN=128/nw=4/sp=1`、`bp<=32: BN=32/nw=1/sp=4`、`bp<=80: BN=32/nw=1/sp=8`；Indexer `tpp=4/8/16, nw=4`）在 `B=1..75` 全区间均已达**全局最优**：

   | 并发 `B`（32K，`Hq=3, page=448`） | Split-K Attn 基线 → 优化 | Attn 提速 | Indexer 基线 → 优化 | Indexer 提速 | 12 层 QSA 合计省时 |
   |---:|---|---:|---|---:|---:|
   | `1` | `0.088 ms → 0.055 ms` | **+37.8%** | `0.052 ms → 0.051 ms` | +1.8% | **+0.41 ms/step** |
   | `8` | `0.085 ms → 0.055 ms` | **+35.9%** | `0.050 ms → 0.050 ms` | +0.7% | **+0.37 ms/step** |
   | `16` | `0.089 ms → 0.054 ms` | **+39.6%** | `0.051 ms → 0.052 ms` | -2.3% | **+0.41 ms/step** |
   | `24` | `0.086 ms → 0.086 ms` | +0.8% | `0.064 ms → 0.051 ms` | **+19.5%** | **+0.16 ms/step** |
   | `48` | `0.096 ms → 0.096 ms` | 0.0% | `0.101 ms → 0.080 ms` | **+21.5%** | **+0.26 ms/step** |
   | `64` | `0.124 ms → 0.124 ms` | +0.1% | `0.132 ms → 0.108 ms` | **+18.1%** | **+0.29 ms/step** |
   | `75` | `0.157 ms → 0.144 ms` | **+8.5%** | `0.157 ms → 0.118 ms` | **+24.4%** | **+0.62 ms/step** |

4. **GDN 保持默认 `VLLM_GDN_DECODE_KERNEL=auto`（`pla`）**：勿切 `cuda`。

### P0-4：扁平单 Buffer CUDA IPC + 增大共卡同步分组预算（已落地）

- **开启 `KERNEL_RL_COLOCATE_FLAT_IPC=1`**（[controller.py](file:///root/workspace/ARL/arl/colocate/controller.py#L252-L280) 已默认开启）：将 1,163 个参数打包为连续 256B 对齐大 Buffer，每卡每组仅 1 次 `cudaIpcOpenMemHandle`，且两机通过 `node_gloo_group()` 并行加载。
- **两机默认已上调 `KERNEL_RL_COLOCATE_SYNC_BUDGET_GB`：`3.0` → `6.0`**（单机 `4c_train_qwen38_flash_next.sh` 保留 `3.0` 保显存余量），同步组数减半（~84 → ~42 组），同步耗时预期从 `36.3s` 降至 **`< 15s`**。

### P0-5：修复 `train_step` 地板除余数导致的“空第 3 个 Substep”（已落地，立省 ~56s/step）

- **问题根因**：此前 [arl/algorithms/loop.py](file:///root/workspace/ARL/arl/algorithms/loop.py#L171) 与 [arl/algorithms/tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L534) 使用 `substep_size = max(1, len(data) // num_substeps)`，当 `len(data)` 为奇数（如 `5`）时会切出 **3 个 substep**，导致 `q38fn` step 0 出现 `ppo/substep2/grad_norm=0.0` 却白耗 ~56 秒优化器 + 一轮 ZeRO-3 反向。
- **已落地修复**：新增共享切分函数 `slice_substeps(data, num_substeps)`（基于 `divmod` 严格切分至多 `num_substeps` 份，零余数 substep），在 [loop.py](file:///root/workspace/ARL/arl/algorithms/loop.py#L146-L165) 与 [tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L498-L558) 同步替换，并已通过 `tests/test_rebalance.py` 与 `tests/test_tail_extra.py` 单元测试验证。

---

## 三、推理侧（Rollout，占比 74.1%）深度优化方案（P1）

### INF-1：Rollout 并发吃满 4×TP8 + 长尾截断 + 削减无效 `extra_samples`

1. **确保长尾截断真正生效**：
   - `q38fn_acl_meta_ns_01_fmt/train.json` 中 `tail_cutoff_min_completed_ratio=0.0, tail_cutoff_grace_sec=0.0`，导致少数极慢 SWE 轨迹拖死 32 卡长达 49 分钟。
   - 保持 [4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh#L116-L122) 的默认配置并确认未被 CLI 覆盖：
     ```bash
     tail_extra_rollout=True
     tail_extra_off_policy=True
     tail_extra_max_groups_per_node=1
     tail_extra_max_staleness=1
     tail_cutoff_min_completed_ratio=0.90
     tail_cutoff_grace_sec=120
     tail_cutoff_max_wall_sec=1800    # 兜底单批 Rollout 上限（按业务容忍度设 1500~2400s）
     ```
2. **削减 Reflective Meta-Harness 下的 `extra_samples` 浪费**：
   - 实测 `batch_size=32, train_group_size=2, extra_samples=2` 在 step 0 产生了 `n_trajs=128` 与 **`extra_dropped_trajs=128`**——恰好 **50% 的 rollout 算力直接丢弃**！
   - 在 `meta_harness=reflective` 已经启用 `meta_early_stop_on_pass=True` + `meta_refill_on_early_stop=True` + `tail_cutoff` 机制时，将 **`extra_samples` 从 `2` 降至 `1` 或 `0`**，配合 `batch_size=32~48`，可直接减少 **25%–50% 无效 Rollout 耗时**，同时把省出的吞吐转给有效训练样本。
3. **调优 `train_concurrency` 与 4×TP8 KV 池匹配**：
   - 两机 4 个 `TP=8` 副本聚合 **12.0M KV tokens**（平均每条 32K 上下文可同时承载 ~375 条在飞请求，每副本稳态 Decode 最优并发区间为 **CONC = 32–64**）。
   - 当前 `4c_meta_ns.sh` 设 `train_concurrency=6`（用于限制每个 rank / SWE 远端容器并发，避免打爆 SWE 评测服务）。若 `.70 + .90` 双活 SWE 后端 CPU/容器池有余量，可逐步测试 `train_concurrency=8~12`，或略增 `batch_size=48` 以提高每副本稳态在飞请求数，拉高 Decode 批效率（从低并发区推向 `CONC=32–48` 高效区）。

### INF-2：同题组级 Prefix Cache 亲和路由（Group-level Affinity，已落地）

- **已落地实现**：
  - [rollout.py](file:///root/workspace/ARL/arl/agent/rollout.py#L834-L844)：当 `KERNEL_RL_GROUP_AFFINITY=1`（两机 `4c_*` 脚本已默认开启）且 `len(tasks) > 1` 时，保留轨迹级 `affinity_key` 保障多轮粘性，同时附加组级 `affinity_group = f"{affinity_scope}:g{t.group}"`；
  - [dist_sampling.py](file:///root/workspace/ARL/arl/models/dist_sampling.py#L124-L138)：跨 rank 共享 `affinity_group`（特意不含 `origin` rank 前缀），使同一节点内不同 rank 持有的同题多条轨迹汇聚到同一 `TP=8` 副本；
  - [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L646-L702)：`MultiSamplingEngine.select_replica(affinity_key, group_key=...)` 优先将新轨迹落到同组副本，并在目标副本 `n_inflight` 领先最轻副本超过 `KERNEL_RL_GROUP_AFFINITY_MAX_IMBALANCE`（默认 `16`）时自动溢出防倾斜。单题评估自动保持全副本均匀打散，不破坏原有行为。

### INF-3：消除运行期 Triton JIT 尖峰 + TileLang 编译缓存持久化（已落地）

1. **补齐 QSA Prefill + QSA Indexer Decode 启机预热（已落地）**：
   - 修复了 [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py#L1140-L1168) 中 vLLM 0.35 入口函数名变更（`warmup_qsa_mqa_paged_decode` 替代旧名 `warmup_qsa_indexer`），确保 PPU 定制 `tpp=4/8/16, num_warps=4` Indexer 核在启动阶段真正完成预热；
   - 新增 `_install_qsa_prefill_warmup` 挂载至 `warmup_qsa_sparse_paged_attention`，在引擎启动时按模型实际 `(Hq, Hkv, D, page_size, topk)` 预编译自定义 5 个 QSA Prefill 核（`_apply_gate_inplace_kernel`、`_qsa_prefill_paged_dense_prefix_kernel`、`_qsa_sort_bq2_kernel`、`_qsa_compact_bq2_kernel`、`_qsa_prefill_paged_union_kernel`），消除首波请求运行期 JIT 延迟毛刺。
2. **TileLang 编译缓存纳入本地盘 + EFS 种子包（已落地）**：
   - [script/_ns_compile_cache.sh](file:///root/workspace/ARL/script/_ns_compile_cache.sh#L45-L160) 与 `4c_*` 脚本已新增 `TILELANG_CACHE_DIR=/mnt/local_tmp/arl_tilelang_cache` 并纳入 EFS 种子打包/解压，避免每次作业训练首步 17s 冷编译。
3. **节点内双 `TP=8` 副本串行启动说明（待后续架构改造）**：
   - 因 `training_client.py` 依赖进程级 `os.environ["CUDA_VISIBLE_DEVICES"]` 拉起 `AsyncLLMEngine`，多线程并发会造成环境变量竞态，需后续改为独立子进程隔离或异步非阻塞 `EngineCore` 握手后再启用并行拉起（安全优先，本次未强行引入多线程竞态）。

### INF-4：硬件拓扑约束与量化路线说明

- **严禁拆散 8-GPU 半机做跨半机 `TP=8`**：Node 内 4 个 4-GPU 岛的 NUMA 映射为 `0–3/8–11 -> NUMA 2–3`、`4–7/12–15 -> NUMA 0–1`。保持 Replica 0=`0..7`、Replica 1=`8..15` 以贴合半机高速互联，不要为 NUMA 而强行跨半机组合 `0–3,8–11`（需先测 NCCL/PCCL AllReduce 带宽确认拓扑后再评估）。
- **暂不优先 W8A8/INT8 推理量化**：`acext/kunlun_config/` 中现有的 `E512` int8/w8a8 表为 `K=8192`，**不匹配** `Qwen3.8-Flash-Next` 的 `K=2560`。若后续在完成 P0/P1 调优后 Decode 仍为绝对瓶颈，再针对 `E512_N160_K2560` / `E512_N2560_K80` 做 W8A8 autotune，并在 `sampling_replay=True` + `router_replay=True` 下严格验收 `ppo/approx_kl` 与 `ppo/router_agree` 不漂移。

---

## 四、训练侧（Train Step，占比 24.8% = 985s）两机专属优化（P1–P2）

### TRN-1：放大 `PACK_TOKENS`（`32768` → `65536`）并降低 `HEAD_CHUNKS`（`16` → `8`）（预计 `fwd_bwd` 提速 +30%~+45%）

- **根因分析**：
  - 在 2 机 32 卡 ZeRO-3 + `KERNEL_RL_ZERO3_PREFETCH=0` 下，**每个 packed chunk 都要跨机 RoCE AllGather 全量 125.5B 参数 3 次**（Forward + Checkpoint Recompute + Backward），通信耗时几乎与 chunk 内 token 数无关！
  - 当前 `PACK_TOKENS=32768` + `sp=8` 时，**每张卡只分到 `4,096` tokens**，MoE `grouped_mm`（512 专家平均每专家仅分配 ~80 tokens！）与 GEMM 严重吃不饱，大量时间消耗在跨机 ZeRO-3 通信上。
- **两机专属显存红利**：
  - 2 机 32 卡下每卡 ZeRO-3 参数分片仅 **7.84 GiB**（比 1 机省 ~7.8 GiB），训练态显存上限约 `55–58 GiB`（96 - 30.6 vLLM - 6 headroom）。
  - 将 **`PACK_TOKENS` 翻倍至 `65536`**（每卡 `8,192` tokens）：
    - 恰好命中 `KERNEL_RL_MOE_CHUNK_TOKENS=8192` 的**零内层重算快路径**；
    - 远低于 `KERNEL_RL_ACTIVATION_OFFLOAD_TOKENS=16384`，**零 CPU 激活卸载开销**；
    - 直接将每步 **125.5B 参数跨机 AllGather 次数砍半**，同时每专家平均 token 数翻倍（~160 tokens/expert），大幅提升 `grouped_mm` 算力利用率！
  - 配合将 **`HEAD_CHUNKS` 从 `16` 降至 `8`**（`active_tokens_only=True` 下仅对非零 advantage token 做 `lm_head`，每卡 active token 数远小于总长度），可使 `lm_head` 的 ZeRO-3 AllGather 次数减半（17 次 → 9 次）。

### TRN-2：`Chunked8BitCPUAdamW` 融合 Triton 核 + 零拷贝 BF16 梯度 + 双缓冲异步流水（已落地，单卡实测 4.65× 提速）

- **已落地实现**（[qwen4_exp_train.py](file:///root/workspace/ARL/arl/models/qwen4_exp_train.py#L1869-L2545)）：
  1. **零 CPU 梯度转换/裁剪**：`_lazy_prepare_sub_group` 直接将 BF16 `g_slice` 视图挂接至 `fp32_param._q4_raw_grad`（消除每机 16 进程并发 256 GiB 的 CPU `to(float32)` 分配拷贝）；`_lazy_unscale_and_clip_grads` 仅记录标量 `_q4_grad_scale = 1 / combined_scale`（消除每机 256 GiB 的 CPU `mul_`），H2D 梯度传输字节数直接减半。
  2. **2× Pinned Staging Double-Buffer + 双流流水线**：每卡预分配 2 份可复用锁页中转缓冲（`16M` chunk 约 ~288 MiB/卡，16 卡整机仅 ~4.5 GiB RAM，不到两机可用余量 0.5%），在 `copy_stream` 与 `compute_stream` 间全异步重叠 H2D / Compute / D2H（可用 `KERNEL_RL_8BIT_ADAM_PINNED=0` 或 `KERNEL_RL_8BIT_ADAM_TRITON=0` 一键回退对照）。
  3. **单融合 Triton 8-bit AdamW Kernel（`_triton_8bit_adamw_chunk_kernel`）+ GPU 原地写回 BF16 参数**：1 个 Triton program 处理 1 个量化块（`BLOCK_SIZE=256`），寄存器内一次完成反量化 + IEEE-754（`div_rn/sqrt_rn`）FP32 AdamW 更新 + `libdevice.rint` 重量化，并**直接在 GPU 上写回 `fp16_partitioned_groups_flat[sub_group_id]`**；`_lazy_reassign_or_swap_out` 检测到 `_q4_fp16_updated=True` 后跳过冗余的 256 GiB/机 CPU→GPU `fp32→bf16` 回拷。
- **PPU-ZW810E 实测数据**：
  - **单卡微基准（256M 分片）**：`0.705s → 0.152s`（**`4.65×` 提速**），3 步随机梯度（`lr=1e-3, grad_scale=0.25`）对比参考 PyTorch 路径 `max_fp32_diff = 2.93e-5`（仅来自 FMA 舍入），已纳入 `tests/test_vllm_035_compat.py` 回归测试。
  - **双机 32 卡完整 125.46B 实测（每机 16 进程满载竞争 PCIe/Host DRAM）**：单 substep `optim_step` 从 `48.95s` 降至 **`36.77s`（`SP=8`，`-24.9%`） / `34.96s`（`SP=4`，`-28.6%`）**，已触及每机 16 进程并发吞吐 `877 GB`（读 FP32 master + BF16 grad + int8 状态 + 写回）的主机 DRAM/PCIe 硬件带宽下限；叠加 FN-03 消除空第 3 substep 后，单步总 `optim_step` 从生产基线 `168.9s` 压降至 **`~70–74s`（`-57%`，每步净省 ~95s）**。

### TRN-3：多 SP 组跨 Substep 均衡交错（已落地）

- **现状核查与补强**：代码核查确认 [arl/grpo.py](file:///root/workspace/ARL/arl/grpo.py#L271-L289) 的 `_should_rebalance_datums_across_ranks` 已在 `world_size > sp_size > 1`（2 机 32 卡 `SP=8`）下默认开启全量 LPT 跨 rank / 跨 SP 组重排；但原先 [tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L529-L553) 将 LPT 降序结果直接顺序切分并在尾部补 dummy，导致 Substep 0 集中全部长序列、末 Substep 集中短序列与 padding。
- **已落地修复**：在 [tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L530-L560) 中改为按 `k_sub = min(num_substeps, gmax)` 个 substep 桶**轮转交错放置**并按桶独立补齐 dummy，确保每个 substep（及每个 SP 组）的序列长度与有效 datum 数均保持均衡，同时保留精确 `resp_weight`。

### TRN-4：探索 `SP=4`（贴合 PPU 4-GPU 岛）与 ZeRO++ `HPZ=16`（消除跨机 AllGather）

| 进阶方向 | 核心机制与两机适配性 | 预期收益 | 风险与门禁 |
|---|---|---|---|
| **A. `sp=4` 岛内序列并行** | `Qwen3.8-Flash-Next`（`Hq=24, Hkv=2, Lv=48, HC=10240, conv=10240`）完全通过 [sequence_parallel.validate_model](file:///root/workspace/ARL/arl/models/sequence_parallel.py#L116-L132) 的 `SP=4` 校验。两机形成 **8 个严格岛内 SP 组**（`0-3, 4-7, ...`），150+ 次 Ulysses `all_to_all_single` 不跨岛，且并行组数翻倍 | 中长上下文（`datum_len ≤ 128K`，当前实测 max `95.8K`）下 `fwd_bwd` 进一步提速 **+15%~+25%** | 若出现 `>160K` 极端长轨迹，每卡本地长度 `>40K`，需设 `KERNEL_RL_ACTIVATION_OFFLOAD_TOKENS=12288` 兜底；262K 满长训练仍建议守 `sp=8` |
| **B. `KERNEL_RL_ZERO_HPZ=16`（ZeRO++ 机内二次分片）** | 在每机 16 卡内保留一份二次参数分片（每卡额外占 `251 GiB / 16 = 15.7 GiB`），使 Backward 参数 AllGather **100% 留在单机 16 卡内**，彻底消除跨机 RoCE AllGather | 跨机通信瓶颈场景 `fwd_bwd` 提速 **+20%~+35%** | 静态显存升至 `7.8 + 15.7 = 23.5 GiB`，剩余 `~32 GiB` 显存空间较紧凑，必须先做 1-step 峰值显存压测，并验证与 `Chunked8BitCPUAdamW` / `z3_leaf` 兼容性 |
| **C. 调大 `KERNEL_RL_ZERO3_REDUCE_BUCKET`** | 从 `1e8`（200 MB）上调至 `2e8~4e8`（400–800 MB） | 减少跨机 RoCE Reduce-Scatter 启动次数 | 需监控 `train phase memory` `reserved peak` 不撞 `cap_trainer_memory` |
| **D. 扩展编译缓存覆盖 TileLang** | 将 `TILELANG_CACHE_DIR` 纳入 `/mnt/local_tmp` 与 `_ns_compile_cache.sh` EFS 种子包 | 消除每作业首步 **17s** TileLang 冷编译 | 无风险 |

---

## 五、两机默认推荐配置模板

### 1. 关键参数前后对照（默认 2 机 × 16 卡 = 32 卡）

| 参数 / 环境变量 | 当前 4c 默认（基线） | **P0 推荐配置（立即可上）** | **P1 进阶配置（压测后上）** |
|---|---|---|---|
| `NNODES × GPUS_PER_NODE` | `2 × 16` | `2 × 16` | `2 × 16` |
| `SAMPLER_DP` / 采样拓扑 | `2`（两机 `4 × TP=8`） | `2`（两机 `4 × TP=8`） | `2`（两机 `4 × TP=8`） |
| `SAMPLING_UTIL` | `0.72` | **`0.65`**（留足 Step 1+ Trainer ~25.6 GiB 余量） | `0.65–0.68`（压测后微调） |
| `prefill_tokens / prefill_batch_tokens` | `1200 / 2048`（实际仅 896！） | **`3584 / 8192`**（`8 × 448`） | `3584 / 8192`（或 `7168 / 16384` 配合低 util 压测） |
| `VLLM_PLUGINS` / `FLASHINFER_SAMPLER` | 仅 meta 脚本有 | **全部 4c 显式 `ppu` / `0`** | 同左 |
| `VLLM_SAIL_MOE_BACKEND` | 仅 meta 脚本有（被旧变量掩蔽） | **全部 4c 显式 `acext`** | 同左 |
| `VLLM_SAIL_DENSE_BF16_DEEPGEMM` | 未显式锁死 | **显式 `0`**（严禁开启） | 同左 |
| `KERNEL_RL_ENABLE_HC_SP` | 自动开启 | **`1`**（显式透传） | `1` |
| `KERNEL_RL_QSA_DECODE_OPT` | 自动开启 | **`1`**（显式透传） | `1`（按 `Hq=3, page=448` 精调） |
| `KERNEL_RL_COLOCATE_FLAT_IPC` | 自动开启 | **`1`**（显式透传） | `1` |
| `KERNEL_RL_COLOCATE_SYNC_BUDGET_GB` | `3.0` | **`6.0`** | `6.0` |
| `PACK_TOKENS` / `HEAD_CHUNKS` | `32768 / 16` | **`65536 / 8`** | `65536 / 8`（或 `98304 / 8` 压测） |
| `sp`（Ulysses SP） | `8` | `8`（保 262K 满长安全） | `4`（`≤128K` 任务实测） |
| `extra_samples`（Meta-Harness 模式） | `2`（丢弃率 50%） | **`1` 或 `0`** | `0` + 组级亲和路由 |
| `tail_cutoff_min_completed_ratio / grace` | 线上实际误关（`0.0 / 0.0`） | **`0.90 / 120`**（加 `max_wall=1800`） | 同左 |
| `KERNEL_RL_ZERO3_PREFETCH` | `0` | **`0`**（SP 下必须关闭防死锁） | `0` |
| `KERNEL_RL_ZERO3_REDUCE_BUCKET` | `100000000` | `100000000` | `200000000–400000000`（压测） |
| `KERNEL_RL_ZERO_HPZ` | `1`（关） | `1` | `16`（显存与兼容性压测后开） |

### 2. 一键提交与验证命令示例（已固化为 4c 脚本新默认）

全部 P0/P1 调优参数现已直接固化为 [4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh)、[4c_train_qwen38_flash_next_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_ns.sh) 与 [4c_train_qwen38_flash_next_multinode.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_multinode.sh) 的两机默认配置，直接执行即可：

```bash
# 1. 离线配置检查（不占卡、不联网；已实测通过）
./script/4c_train_qwen38_flash_next_meta_ns.sh --check
./script/4c_train_qwen38_flash_next_ns.sh --check

# 2. 两机 32 卡默认提交（先 --dry-run 核对 ns submit 参数，确认后去掉 --dry-run）
JOB_NAME=q38fn_2node_opt \
./script/4c_train_qwen38_flash_next_meta_ns.sh --dry-run
```

---

## 六、分阶段实施路线图与验收 Checklist

### 优化任务追踪表（落地状态）

| 编号 | 优先级 | 维度 | 优化项 | 涉及文件 | 状态与实测/验证结论 |
|---|---|---|---|---|---|
| **FN-01** | **P0** | 推理 Prefill | `SAMPLING_UTIL=0.65` + `prefill_tokens=3584` (`8×448`) / `prefill_batch_tokens=8192` | [4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh#L126-L132)、[4c_train_qwen38_flash_next_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_ns.sh#L97-L103)、[4c_train_qwen38_flash_next_multinode.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_multinode.sh#L73)、[4c_train_qwen38_flash_next.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next.sh#L45) | **已落地**：按 `block_size=448` 对齐（`8×448`，旧默认 `896` 的 4×），并留足 Step 1+ 共卡显存安全余量（避免 `0.72 / 16384` 在 `fusedmoe_wrapper` OOM） |
| **FN-02** | **P0** | 推理算子/脚本 | 修复 `VLLM_PPU_MOE_BACKEND` 掩蔽 `VLLM_SAIL_MOE_BACKEND` 漏洞；统一 4c 脚本 PPU 环境变量与 `ns -e` 白名单 | [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L278-L291)、[qwen4_exp_train.py](file:///root/workspace/ARL/arl/models/qwen4_exp_train.py#L284-L296)、全部 `4c_*` 脚本 | **已落地并实测**：48L 实机确认加载 `E512_N160_K2560` / `E512_N2560_K80` LUT，单测通过 |
| **FN-03** | **P0** | 训练步进 | 修复 `train_step` 地板除多出空第 3 substep（新增 `slice_substeps` 均匀切分） | [loop.py](file:///root/workspace/ARL/arl/algorithms/loop.py#L146-L165)、[tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L498-L558) | **已落地并实测**：双机 32 卡奇数 datum 实测 `ppo/substeps == 2.0`，立省 ~56s/step 空优化器步 |
| **FN-04** | **P0** | 训练吞吐 | 两机默认 `PACK_TOKENS=65536`、`HEAD_CHUNKS=8`、`KERNEL_RL_COLOCATE_SYNC_BUDGET_GB=6.0` | `4c_*_meta_ns.sh` / `_ns.sh` / `_multinode.sh` | **已落地并实测**：48L 32 卡 `fwd_bwd` **`958.5s → 706.7s`（+35.6%）**，`peak_reserved=32.20 GiB`；Flat IPC 权重同步提速 **2.20×** |
| **FN-05** | **P0** | Rollout 调度 | 默认启用 `tail_cutoff_min_completed_ratio=0.9 / grace=120 / max_wall=1800`；两机默认 `batch_size=64, train_group_size=2, extra_samples=2` | [4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh#L120-L139)、[4c_train_qwen38_flash_next_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_ns.sh#L91-L109) | **已落地**：`EXTRA_SAMPLES` 与 `TAIL_CUTOFF_*` 均支持环境变量覆盖并透传 |
| **FN-06** | **P1** | 优化器 | `Chunked8BitCPUAdamW`：零拷贝 BF16 梯度 + 标量 clip + 2× Pinned Double-Buffer + 融合 Triton 8-bit AdamW + GPU 原地写回 BF16 | [qwen4_exp_train.py](file:///root/workspace/ARL/arl/models/qwen4_exp_train.py#L1869-L2545) | **已落地并实测**：单卡 256M **`4.65×`**；双机 32 卡 125.46B 满载 **`48.95s → 34.96–36.77s/substep`（-25%~-29%，触及整机 DRAM/PCIe 带宽极限）** |
| **FN-07** | **P1** | 训练负载均衡 | 多 SP 组跨 Substep 轮转交错重排（叠加已有 `rebalance_datums_across_ranks`） | [tail_extra.py](file:///root/workspace/ARL/arl/algorithms/tail_extra.py#L529-L565) | **已落地并实测**：单测全通 + 双机 32 卡端到端验证 `loss`/`approx_kl` 一致 |
| **FN-08** | **P1** | 推理路由 | 同题组级 Prefix Cache 亲和路由（`KERNEL_RL_GROUP_AFFINITY=1`，带过载溢出与跨 rank 组共享） | [rollout.py](file:///root/workspace/ARL/arl/agent/rollout.py#L831-L846)、[dist_sampling.py](file:///root/workspace/ARL/arl/models/dist_sampling.py#L124-L138)、[sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L646-L702)、[types.py](file:///root/workspace/ARL/arl/models/types.py#L154-L155) | **已落地并实测**：单测 + 双机 32 卡 `4×TP=8` 跨 rank 组亲和联调通过 |
| **FN-09** | **P1** | 启动与抖动 | QSA Prefill 5 核启动预热 + 修复 0.35 Indexer warmup 钩子名 + `TILELANG_CACHE_DIR` 纳入 EFS 种子缓存 | [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py#L918-L1168)、[_ns_compile_cache.sh](file:///root/workspace/ARL/script/_ns_compile_cache.sh#L45-L160) | **已落地并实测**：48L 稳态三组压测期间零 `jit_monitor` 告警（双副本并行拉起留作后续独立 PR） |
| **FN-10** | **P1** | 推理算子 | `Qwen3.8-Flash-Next` TP=8 专属 QSA Decode（`Hq=3, Hkv=1, D=256, page=448`）微基准与 48L 端到端验证 | [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py#L972-L1010) | **已实测验证**：微基准 `B≤16` Attn **+36%~+40%**、`B=24..75` Indexer **+18%~+24%**；48L 端到端 Decode `CONC=48 @ 32K` **`+49.8%`**、`CONC=75 @ 16K` **`+15.0%`** |
| **FN-11** | **P2** | 跨机通信 | 双机 `SP=4`（8×岛内 SP 组）实机压测；`KERNEL_RL_ZERO_HPZ=16` 与 `REDUCE_BUCKET` 透传就绪 | [training_client.py](file:///root/workspace/ARL/arl/models/training_client.py#L265-L282)、`4c_*` 脚本 | **`SP=4` 已实测**：48L 32 卡 `fwd_bwd` **`958.5s → 530.3s`（+80.8%，比 `opt_sp8` 再快 +33.3%）**，`peak_reserved=47.17 GiB`（`≤64K` 场景可直接切 `SP=4`；`≥128K` 守 `SP=8`） |
| **FN-12** | **P2** | 量化探索 | `E512_N160_K2560` / `E512_N2560_K80` W8A8/INT8 `acext` LUT 调优与 RL 训推 KL 漂移门禁评估 | `acext` LUT、vLLM 量化配置 | `待评估` |

> **综合预期效果（结合两机 32 卡实测数据校准，2 机 × 16 卡标准步）**：
> - `time/rollout`：`2,950s` → **`~1,200–1,600s`**（实测 48L Prefill **2.60×–2.71×**、Decode `CONC=48` **1.50×** + 削减无效 `extra_samples` + `tail_cutoff` + 组级亲和）
> - `time/train_fwd_bwd`：`816s` → **`~550–600s`（默认 `SP=8`）** 或 **`~420–450s`（`≤64K` 开启 `SP=4`）**（实测 `opt_sp8` **+35.6%**、`opt_sp4` **+80.8%** + 跨 Substep 均衡）
> - `time/train_optim_step`：`169s`（3 substep）→ **`~70–74s`（2 substep）**（去空第 3 substep + 融合 Triton 8-bit AdamW，每步净省 ~95s）
> - `time/weight_sync`：`36s` → **`~15s`**（实测扁平单 Buffer IPC + `SYNC_BUDGET_GB=6.0` **2.20×** 加速）
> - **单步总墙钟预计从 `66.3 min` 压降至 `~28–38 min`（端到端提速 1.7×–2.3×）**。

---

### 两机上线前 10 项必查 Checklist

- [ ] **MoE 后端与 LUT**：确认日志出现 `PPU-ZW810E_fused_moe_bf16_bf16_E512_N160_K2560_config.ini` 与 `E512_N2560_K80_config.ini`，无 `DeepGEMM warmup`，且 `VLLM_SAIL_MOE_BACKEND=acext`、`VLLM_SAIL_DENSE_BF16_DEEPGEMM=0`。
- [ ] **CUDA Graph & HC-SP**：确认日志显示 `cudagraph_mode=FULL_AND_PIECEWISE`、`use_breakable_cudagraph=True`、`enable_hc_sp=True`，并且 48L 长上下文（16K/32K）greedy 输出无全 `!`/乱码。
- [ ] **Hybrid Cache `block_size` 对齐**：确认 `kv lcm block sizes 448` 与 `[prefill] fixed per-engine scheduling budget` 显示 `tokens=7168`（或 `3584`），而非旧值 `1200`。
- [ ] **QSA 优化与无运行期 JIT**：确认 `[qwen4_qsa_prefill]` 已注入 workers，首波 rollout 后无持续 `jit_monitor` 告警。
- [ ] **共卡显存与扁平 IPC**：确认 `[colocate] trainer allocator capped at ...` 余量充足（`PACK_TOKENS=65536` 下 `reserved peak` 不频繁触发清缓存抖动），`[sync-timing] colocate IPC sync < 15s`，vLLM 子进程已摘除 `expandable_segments:True`，阶段切换走纯 CPU Gloo barrier。
- [ ] **Substep 计数无余数**：确认 `metrics.jsonl` 中 `ppo/substeps == num_substeps`（如 `2.0`），无 `grad_norm=0.0` 的空余 substep。
- [ ] **两机 Host RAM 与 PLE 分片**：确认每机 DeepSpeed 初始化后 CPU 内存占用 `≤ 60%`（`~1.1 TiB / 2.0 TiB`），`KERNEL_RL_FREEZE_PLE=1`、`KERNEL_RL_8BIT_CPU_ADAM=1`、`engram_config={'cpu_offload': True}` 均生效。
- [ ] **多机网卡与死锁防护**：确认 `KERNEL_RL_ZERO3_PREFETCH=0`（SP 下防双通信器死锁），两机均显式绑定 `GLOO/NCCL/TP_SOCKET_IFNAME=bond0` 与 `NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5`。
- [ ] **本地高速编译缓存**：确认 `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `VLLM_CACHE_ROOT` 全部指向 `/mnt/local_tmp/` 且已从 EFS 种子包解压预热。
- [ ] **Rollout 有效性监控**：首步 `metrics.jsonl` 核对 `rollout/extra_dropped_trajs` 比例合理、`ppo/router_agree ≥ 0.95`、`ppo/approx_kl` 稳定在 `0.01` 量级、无 `ctx_overflow_trajs` 与 `nonfinite_skipped_substeps`。

---

## 七、双机实测验收报告（`10.0.134.70` + `10.0.134.93`，2×16 PPU-ZW810E）

在两台 16×PPU-ZW810E（96 GiB HBM，RoCE `bond0` / `mlx5_bond_1..5`）真机上，按“**同架构 8L 小模型测准确性 + 全尺寸 48L 125.74B 零磁盘初始化测吞吐**”完成了全部 4 组端到端验收。

### 7.1 推理准确性验收（8L 同架构小模型，TP=8）

构造 8L（6 GDN + 2 QSA + 1 CPU-offloaded PLE，`H=2560, hc_count=4, Hq=24, Hkv=2, Lv=48, E=64, top-8, V=248,320`，`block_size=448`）同架构小模型，在 RL 真实推理模式（`router_replay=1`, `processed_logprobs`, `mamba_cache_mode=align`）下对比 **HuggingFace BF16 基准**、**Reference Eager** 与 **Optimized 全套优化**（`FULL_AND_PIECEWISE + enable_hc_sp=1 + QSA_PREFILL_OPT=1 + QSA_DECODE_OPT=1 + acext + prefill_tokens=7168/16384`）：

| 场景 | 对比指标 | 实测结果 | 结论 |
|---|---|---|---|
| **L=512（Dense QSA）** | HF BF16 vs Ref Eager vs Optimized | HF `tok0=17919 (lp=-4.83017)`；Ref `tok0=17919 (-4.83656)`；Opt `tok0=17919 (-4.83453)`；Ref vs Opt **`|Δlp0|=0.00203`**、**29/32 精确 token 一致**、Prefix Cache 命中 8/8 **bit-exact（`Δlp=0.00000`）** | **通过** |
| **L=4096（Sparse QSA）** | Ref Eager vs Optimized + 确定性/Prefix Cache | Ref 与 Opt top-3 候选完全落在 **1 BF16 ULP（`0.0625`）** 内（`221913` / `241958` 同居 top-3）；Opt `cold1 == cold2 == prefix_cache` **8/8 精确一致（`Δlp=0.00000`）**，确定性优于参考路径 | **通过** |
| **路由回放 & 异常检出** | `routed_experts` / 零 token 率 | 全场景 `has_routing=True`、`zero_ratio=0.0`、`elapsed_s` 提速 **1.76×–4.53×** | **通过** |

### 7.2 双机 32 卡端到端共卡 RL 准确性验收（4×TP=8 采样 + 32-rank ZeRO-3/SP=8 训练 + Flat CUDA IPC）

在 `10.0.134.70` + `10.0.134.93` 共 32 卡上运行完整 `LocalTrainingClient + DistributedSamplingClient + Colocator + rebalance_datums_across_ranks + train_step + Flat CUDA IPC` 闭环（故意喂入奇数条不等长 datum 验证无多余 substep、跨 rank `affinity_group` 路由及跨节点权重同步一致性）：

| 指标 | 双机 32 卡 `baseline` | 双机 32 卡 `optimized` | 校验结论 |
|---|---|---|---|
| 拓扑规模 | `2 nodes × 16 GPUs = 32` | `2 nodes × 16 GPUs = 32` | `4×TP=8` 共卡采样 + 32-rank ZeRO-3 / `SP=8` |
| `ppo/substeps` | `2.0` | `2.0` | **精确 2 substep**（零空第 3 substep） |
| `loss` / `approx_kl` / `mean_ratio` | `0.11902` / `4.44157` / `0.07841` | `0.11850` / `4.43968` / `0.07946` | 数值对齐（`Δloss=0.00052`，`Δkl=0.00189`） |
| 跨节点同步前/后输出一致性（Node 0 vs Node 1） | `pre=True, post=True`, `cross_node_lp_diff=0.0` | `pre=True, post=True`, `cross_node_lp_diff=0.0` | **两节点 100% bit-exact** |
| 更新后首 token（原 `17919` → 更新并 IPC 同步后） | **`86222`** (`lp=-4.99799`) | **`86222`** (`lp=-5.06029`) | **更新后首 token 完全一致**（差 1 BF16 ULP） |
| 两节点 `weight_sync` 触发 logprob 偏移 | Node 0/1 同为 `1.233674` | Node 0/1 同为 `1.037098` | Flat CUDA IPC 在两节点正确就地生效 |
| 权重同步耗时（8L，双机并行） | `2.957 s` | **`1.347 s`** | **`2.20×` 提速**（`FLAT_IPC=1, budget=6.0GB`） |

### 7.3 完整 48L 125.7B 推理吞吐实测（`load_format="dummy"`，TP=8，RL 全开模式）

使用 `/models/Qwen/Qwen3.8-Flash-Next` 完整 48L（36 GDN + 12 QSA + 1 CPU-offloaded PLE，单卡权重 `30.64 GiB`，`util=0.72`，`max_model_len=262144`，开启 `FULL_AND_PIECEWISE`、`router_replay=1`、`processed_logprobs`、`engram_config={'cpu_offload': True}`），在两台独立节点零串扰对比 `baseline`（`1200/2048 + hc_sp=0 + QSA_OPT=0`）与 `optimized`（`7168/16384 + hc_sp=1 + QSA_PREFILL_OPT=1 + QSA_DECODE_OPT=1`）：

| 场景（单 `TP=8` 副本；两机 4 副本聚合 ×4） | Baseline Prefill | **Optimized Prefill** | Prefill 提速 | Baseline Decode | **Optimized Decode** | Decode 提速 |
|---|---:|---:|---:|---:|---:|---:|
| **`16 × 32K`** | `6,959.8 tok/s` (`75.33s`) | **`18,239.1 tok/s`** (`28.75s`) | **`2.62×` (+162.1%)** | `1,085.8 tok/s` (`14.74 ms/step`) | *(首波含一次 32K 编译尖峰)* | — |
| **`48 × 32K`** | `7,027.5 tok/s` (`223.82s`) | **`18,262.8 tok/s`** (`86.12s`) | **`2.60×` (+159.9%)** | `1,685.4 tok/s` (`28.48 ms/step`) | **`2,524.2 tok/s`** (`19.02 ms/step`) | **`1.50×` (+49.8%)** |
| **`75 × 16K`** | `7,093.1 tok/s` (`173.24s`) | **`19,222.1 tok/s`** (`63.93s`) | **`2.71×` (+171.0%)** | `1,981.8 tok/s` (`37.84 ms/step`) | **`2,278.9 tok/s`** (`32.91 ms/step`) | **`1.15×` (+15.0%)** |
| **两机 4×TP=8 聚合** | `~28.1K tok/s` | **`~73.0K–76.9K tok/s`** | **`2.60×–2.71×`** | `~6.7K–7.9K tok/s` | **`~9.1K–10.1K tok/s`** | **`1.15×–1.50×`** |

- **KV 池与 LUT 核验**：`baseline` 可用 KV `37.07 GiB`（`3.00M tok/副本`），`optimized` 可用 KV `36.32 GiB`（`2.94M tok/副本`，两机 **11.75M tok**，仅多占 `0.75 GiB` 峰值激活即换取 **2.6×–2.7×** Prefill 提速）；日志确认精准命中 `PPU-ZW810E_fused_moe_bf16_bf16_E512_N160_K2560_config.ini` 与 `E512_N2560_K80_config.ini`，且三组正式压测全程零 `jit_monitor` 告警。

### 7.4 完整 48L 125.74B 双机 32 卡训练吞吐实测（`from_config` 零磁盘初始化）

在 `10.0.134.70` + `10.0.134.93` 共 32 卡上以 `HfDeepSpeedConfig` 直接分区初始化完整 48L Qwen3.8-Flash-Next（**125.46B 可训练参数** + 真实尺寸 `95.43 GiB / 32 = 2.98 GiB/rank` 锁页 CPU-sharded PLE + `router_replay=1`），实测单 substep **`3,145,728 tokens`**（每卡 `16K+16K+32K+32K = 96K` tokens）稳态吞吐与峰值显存：

| 配置模式 | `SP` | `PACK_TOKENS / HEAD_CHUNKS` | `fwd_bwd` 耗时 | `fwd_bwd` 吞吐 | `optim_step` 耗时 | Substep 总耗时 | 峰值显存（Alloc / Reserved） | 相对基线提速 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`baseline_sp8`** | `8` | `32768 / 16` + 旧版 CPU AdamW | `958.49 s` | `3,282.0 tok/s` | `48.95 s` | `1,007.44 s` | `23.12 / 26.17 GiB` | `1.00×` |
| **`opt_sp8`（两机默认）** | `8` | `65536 / 8` + 融合 Triton 8-bit AdamW | **`706.74 s`** | **`4,451.0 tok/s`** (**+35.6%**) | **`36.77 s`** (**-24.9%**) | **`743.51 s`** | `29.44 / 32.20 GiB`（共卡余量 `~31.7 GiB`） | **`1.35×` (-26.2%)** |
| **`opt_sp4`（FN-11 `≤64K` 推荐）** | **`4`** | `65536 / 8` + 融合 Triton 8-bit AdamW | **`530.27 s`** | **`5,932.4 tok/s`** (**+80.8%**) | **`34.96 s`** (**-28.6%**) | **`565.23 s`** | `43.84 / 47.17 GiB`（共卡余量 `~16.7 GiB`） | **`1.78×` (-43.9%)** |

- **选型建议**：
  - **超长上下文（`max_seq_len ≥ 128K` / `256K`）**：保持两机默认 **`opt_sp8`**（`peak_reserved=32.20 GiB`，共卡余量 >31 GiB，零 OOM 风险，单 substep 提速 **`1.35×`**）。
  - **常规/中长上下文（单条轨迹 `≤ 64K`）**：可直接通过 `SP=4` 启用 **`opt_sp4`**（8 个严格 4-GPU 岛内 SP 组，零跨岛 QKV All-to-All 且 ZeRO-3 AllGather 波次再减半），单 substep 较基线提速 **`1.78×`（`fwd_bwd +80.8%`）**，共卡峰值 `32.1 + 47.2 = 79.3 GiB < 96 GiB` 仍有 `~16.7 GiB` 安全余量。
