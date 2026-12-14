# PPU-ZW810E 显卡推理与 RL 训练调优注意事项

> 本文档总结自集群 `PPU-ZW810E`（96 GiB/卡，16 卡/机）上运行 vLLM 0.35（`vllm-sail`）与 ARL 共卡 RLHF 训练（Qwen3.8-Flash-Next、Qwen4-35B-A3B 等 GDN + QSA + PLE + MoE 混合架构）的实测经验与避坑清单。

---

## 一、PPU-ZW810E 硬件与运行时特征速览

| 维度 | 实测规格 / 行为 | 调优含义 |
|---|---|---|
| 单卡显存与算力标识 | 96 GiB/卡，CUDA 兼容报告 **`CC=(8, 0)`** | 不支持 Hopper `CC ≥ 9.0` 特性（如 TMA、FA3 QSA `qsa_allow_aiu`、`cooperative_topk`），相关路径需确认已正确回退到 PPU 定制核或优化 Triton 核 |
| 节点拓扑 | 16 卡/机 = **4 个 4-GPU 岛**（`0–3 / 4–7 / 8–11 / 12–15`）= 2 个 8-GPU 半机；主机 RAM 2.0 TiB；4 个 NUMA 节点（岛 `0–3`/`8–11` 挂 NUMA 2–3 CPU `48-95,144-191`，岛 `4–7`/`12–15` 挂 NUMA 0–1 CPU `0-47,96-143`） | 小激活 MoE 优先按 4-GPU 岛切 `DP×TP4`（勿开 `EP=4`）；超大权重按半机切 `TP=8`；宿主机无 `numactl` 时可用 `taskset` 按岛绑核 |
| 并发调度能力 | **无抢占式 MPS** | 共卡训练/采样切换严禁使用 NCCL barrier 自旋，否则饿死同卡 vLLM worker 导致死锁 |
| 必备运行时环境变量 | `UMD_PLATFORM_TYPE=1`、`HGGC_DRIVER_CANDIDATE=UMD`、`VLLM_PLUGINS=ppu`、`VLLM_USE_FLASHINFER_SAMPLER=0`、`VLLM_SAIL_MOE_BACKEND=acext`（ARL 已自动默认） | 缺 `VLLM_PLUGINS=ppu` 或误开 FlashInfer Sampler 会在 PPU 上报错或回退慢路径；显式设 `acext` 可跳过 21s DeepGEMM warmup |
| 集群驱动版本 | 存在 `2.1.1` 与 `2.1.5` 混部节点 | 跨驱动或升级 vLLM 版本后，**必须复测 FULL CUDA Graph 正确性** |

---

## 二、MoE 调优：`acext` BF16 LUT 是最大单点收益（+40% ~ +60%）

### 1. 必开 `acext` 后端并配齐对应模型的 LUT
- **核心约束**：未显式指定 `VLLM_SAIL_MOE_BACKEND` 时，`vllm-sail` 默认走 `PPUDeepGemmExperts`（启动触发 21s DeepGEMM warmup）；显式设 **`VLLM_SAIL_MOE_BACKEND=acext`**（ARL [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L276-L286) 已在 PPU 上自动默认设置）可跳过 21s warmup 并稳定命中 **`acext` 按 `(E, N_per_tp, K_per_tp)` 精确匹配的 `.ini` 调优表**，中高并发 Decode 略优于 DeepGEMM（+0.2%–0.9%）。
- **典型踩坑**：
  - 镜像若仅内置 `E512`（Qwen3.8-Flash-Next）表而缺少 `E256`（Qwen4-35B-A3B）表，运行时会在 `[moe lut]` 回退到默认 heuristic，单层 MoE 慢 **1.11×–1.74×**。
  - **严禁在 ZW-810E 开启 `VLLM_SAIL_DENSE_BF16_DEEPGEMM=1`**：实测在 `shared_expert.expert_gate`（`N=1`）处触发 `hggcErrorLaunchFailure` 崩溃，且微基准显示 Decode 形状（`M=16/48`）比默认 `acblas` 慢 **2×**。
  - **不要在 4-GPU 岛上开启 `enable_expert_parallel=True`（`EP=4`）**：`acext` 缺少 `E64` LUT 且小 batch All2All 延迟高，实测 `CONC=16` Decode 慢 **-9.5%**、`CONC=48` 慢 **-1.9%**，保持 `TP=4 (EP=1)` 最优。
- **实测收益（40L Qwen4-35B-A3B，1×TP4，`FULL_AND_PIECEWISE`）**：
  - 仅补充 `/root/share/script/vllm-sail-wheels/acext-luts-e256/*.ini` 后，vLLM 0.35 Decode 吞吐即从 `969.7 / 1,729.8 / 2,501.4 tok/s` 提升至 **`1,403.0 / 2,760.1 / 3,497.1 tok/s`**（`CONC=16 / 48 / 75`，分别提升 **+45% / +60% / +40%**）。

### 2. 部署与验证注意点
- **验证生效**：运行日志中必须出现对应 TP 形状的加载记录，例如 TP=4 下应见到：
  ```text
  [moe lut] loaded config: .../PPU-ZW810E_fused_moe_bf16_bf16_E256_N256_K2048_config.ini
  [moe lut] loaded config: .../PPU-ZW810E_fused_moe_bf16_bf16_E256_N2048_K128_config.ini
  ```
- **不要覆盖丢表**：使用 `ACEXT_GEMM_CONFIG_DIR` 覆盖默认目录时，**必须先拷贝 `acext/kunlun_config/*.ini` 再叠加新表**，否则会丢失原有 `E512` / `int8` / `w8a8` 表。
- **固化进镜像**：新模型上线并完成 autotune 后，务必把新 `.ini` 目录纳入 `scripts/bake_asllm_image.sh` 的拷贝清单并重新烘焙镜像。

---

## 三、CUDA Graph 策略：混合模型必须开 `FULL_AND_PIECEWISE`

### 1. 为什么不能只开 `PIECEWISE`
- 在 40+ 层混合线性注意力模型（GDN + QSA）上，仅开 `PIECEWISE` 会使每步 Decode 在数十个分段图之间反复回落 Python/eager 调度。
- 低并发（`B ≤ 16`）时 CPU launch 开销会直接主导单步耗时，容易出现**低并发性能倒挂**（小 batch 单步反而慢于大 batch）。
- 开启 `FULL_AND_PIECEWISE`（配合对应模型的 BF16 MoE LUT）后，可消除分段回落带来的调度开销，40L Qwen4-35B-A3B 在 `CONC=16, 32K` 下可达 **`1,403.0 tok/s`（`11.40 ms/step`）**。

### 2. vLLM 0.35 的 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`
- vLLM 0.35 对 Qwen4Exp/Qwen4Moe 默认自动开启 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，同时会将 `compilation_config.mode` 设为 `CompilationMode.NONE`。
- **实测表现**：
  - **图捕获快且省显存**：35/35 PIECEWISE + 19/19 FULL 仅需 **`12s / 0.13 GiB`**。
  - **不要盲目关闭它**：在 8L Qwen4-MoE 单卡消融（5 轮稳态）中，保持默认 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 全面快于强制关闭它（`=0` 走 `VLLM_COMPILE`）：
    - `16×1K`：`0.292s (56.0K tok/s)` vs `VLLM_COMPILE 0.308s (53.3K)`（**默认快 +5.1%**）
    - `16×1152`：`0.341s (54.0K tok/s)` vs `VLLM_COMPILE 0.362s (50.9K)`（**默认快 +6.1%**）
    - `16×2K`：`0.586s (55.9K tok/s)` vs `VLLM_COMPILE 0.615s (53.3K)`（**默认快 +4.9%**）
    - `16×4K` 稳态单请求间隔：`78 ms/req` vs `VLLM_COMPILE 82 ms/req`（**默认快 +5.1%**）

### 3. 正确性校验铁律（防静默乱码）
- 早期 vLLM 0.19 在 PPU 上对混合线性注意力开 FULL 图会**不报错但静默输出全 `!`（token 0）**。
- **规则**：凡切换 vLLM 版本、升级 PPU 驱动或引入新混合架构后，开启 `FULL_AND_PIECEWISE` 之前必须跑一次完整层数的：
  1. 真实中英文 + 代码 prompt 生成检查（确认无重复 `!` / `zero_ratio == 0`）；
  2. `16K` / `32K` 长上下文 greedy 校验；
  3. Prefix Cache + Sleep/Wake 回归。

---

## 四、稀疏注意力（QSA）、混合缓存（GDN/Mamba）与 Prefill 调优

### 1. QSA Prefill + QSA Decode 双路加速与 HyperConnection SP
- PPU 上当前 FA3 wheel 无 `qsa_allow_aiu` 参数，QSA 会自动走 Triton 实现。
- **QSA Prefill 快路径（默认开启）**：由 ARL [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py) 通过 `PYTHONPATH` `sitecustomize` hook 自动注入 workers（`KERNEL_RL_QSA_PREFILL_OPT=1`），开启 **Dense Prefix（`seq_len ≤ 2048` 跳过 top-k）+ BQ=2 Block-Union + Fused Gate**。
- **QSA Decode PPU-ZW810E 定制 Triton 调度表（默认开启）**：上游 vLLM 0.35 的 QSA Decode 配置按 GB300 调优（`B≤24` 强行 `splits=64`，Indexer `tpp=1..2, nw=2`）。ARL [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py#L925-L1110)（`KERNEL_RL_QSA_DECODE_OPT=1`）已针对 ZW-810E 自动覆写并覆盖启动预热（零运行期 JIT 毛刺）：
  - `_qsa_sparse_paged_gqa_splitk_kernel`：`bp≤16` 改单 pass `(BN=128, sp=1, nw=4)`（微基准 **+24.4% ~ +30.6%**，省去 merge 核与 FP32 workspace），`bp≤32` 用 `sp=4`，`bp≤80` 用 `sp=8`（`B=75` **+7.2%**）；
  - `_qsa_mqa_paged_uniform_kernel`（Indexer）：改为 `tpp=4/8/16, num_warps=4`（微基准 `B=16..96` **+17.5% ~ +43.5%**）；
  - 40L 端到端实测单开此项即让 `CONC=48, 32K` Decode 提速 **+2.1%**（`16.75 -> 16.41 ms/step`），`CONC=75, 16K` 提速 **+1.2%**（`20.25 -> 20.00 ms/step`）。
- **HyperConnection + PLE Sequence Parallel（`enable_hc_sp=True`，默认开启）**：
  - ARL [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L263-L274) 对 vLLM 0.35+ Qwen4Exp `TP>1` 自动启用 `enable_hc_sp=True`（可通过 `KERNEL_RL_ENABLE_HC_SP=0` 关闭）。
  - 实测收益：`48×32K` Prefill 暴涨 **+23.6%**（`17.7K -> 21.9K tok/s`），可用 KV 反而增加 **+0.21 GiB**（峰值激活 `0.87 -> 0.66 GiB`），叠加 QSA Decode 优化后 `CONC=75, 16K` Decode 达 **`3,902.5 tok/s`（+5.4%）**；仅极低并发 `CONC=1` 有 ~0.8ms 通信开销（单请求低延迟场景可设 `KERNEL_RL_ENABLE_HC_SP=0`）。
- **GDN Decode 核保持默认 `pla`**：精确稳态消融表明，默认 `VLLM_GDN_DECODE_KERNEL=auto`（`pla`）在中高并发全面快于 `cuda`（+1.6%–2.3%），且 profiler 实测 30 层 GDN PLA 仅占总 GPU 耗时 ~3.5%。

### 2. `block_size` 对齐与 `prefill_tokens` 预算
- 混合缓存开启 `enable_prefix_caching=True` 时，vLLM 0.35 会自动按实际 `block_size` 对齐中间 prefill 分块，不同模型的实际 `block_size` 不同（例如 Qwen4-35B-A3B 为 `block_size = 576`）。
- **调优建议**：
  - 基础配置将 `prefill_tokens` 设为 **`8 × block_size`**（如 Qwen4-35B-A3B 用 `4608`），`prefill_batch_tokens=8192`。开启 `enable_hc_sp=True` 后激活显存下降，可进一步放大至 **`16 × block_size = 9216`**、`prefill_batch_tokens=16384`，可将 48×32K / 75×16K Prefill 再推高至 **`23.4K–24.3K tok/s`（综合 +32% ~ +34%）**，仅消耗 ~0.12 GiB KV。
  - 需保证 `prefill_tokens ≥ block_size + decode_headroom`，避免活跃 Decode 挤占预算导致 Chunked Prefill 退化为逐条串行。

### 3. Triton JIT 预热与短突发测速注意点
- **警惕运行期 JIT 尖峰**：日志若出现 `jit_monitor.py: Triton kernel JIT compilation during inference`（如 `_qsa_merge_splitk_kernel`、`_qsa_prefill_paged_union_kernel`、`4K` 首次进入 sparse 路径等），单次编译会造成 1–3 秒延迟毛刺。上线或基准压测前需对典型 `(conc, seq_len)`（含 `≤2K` dense 与 `>2K` sparse）充分 warmup。
- **避免拿单次 `<1s` 短突发判定性能**：8L 逐请求波次实测显示，异步并发提交 `16×1K` 时，首条到达 `EngineCore` 的请求容易独自触发第 1 步，把原本 4 波拆成 **5 波**（`1 + 4 + 4 + 4 + 3`），仅 100ms 级波次差异就能造成 >10% 吞吐表观波动。应使用多轮稳态或中长上下文（16K/32K）评估。
- **排查 CUDA Graph 下的全列扫描**：若发现开 FULL 图后 `1K` 与 `32K` Decode 单步耗时几乎相同且偏高，需检查 QSA kernel 是否在图捕获时将 `columns` 固定为 `65536` 且未按 `visible_blocks` 提前退出。

---

## 五、并行拓扑（TP / DP）选择

- **小激活 MoE（如 Qwen4-35B-A3B，激活 ~3B）→ 优先 `DP × TP=4`**：
  - 切 `TP=8` 时每卡计算量太小，AllReduce 同步与 kernel launch 占比过高；切 `4 × TP=4` 恰好贴合 16 卡机的 4 个 4-GPU 岛，通信域减半、聚合 KV 与并发吞吐翻倍（单副本可用 KV ~43–44 GiB/卡，约 4.1M–4.3M tokens）。
- **大权重模型（如 125.5B Qwen3.8-Flash-Next）→ 必须 `TP=8`**：
  - 贴合 8-GPU 半机拓扑，单卡权重压至 ~31 GiB，留出 ~50 GiB KV；切 `TP=4` 会因权重占 ~62 GiB 导致 KV 严重不足或 OOM。
- **避免使用 vLLM 内置 `data_parallel_size`**：在 PPU 混合模型 + RL 权重同步路径上稳定性未验证，推荐通过多独立 TP 副本（`MultiSamplingEngine`）按在飞请求数 / affinity 调度。

---

## 六、显存、PLE 与宿主机内存管理

1. **PLE（Engram）必须放 CPU**：
   - Qwen4-35B-A3B / Qwen3.8-Flash-Next 的 PLE 词表高达 38–95 GiB。
   - 推理侧：通过 `engram_config={"cpu_offload": True}` 开启。
   - 训练侧：保持 `KERNEL_RL_FREEZE_PLE=1`，按全集群 rank 分片到 pinned CPU RAM（0 GPU 显存、0 AdamW 状态）。
2. **`expandable_segments:True` 与 vLLM CuMem / PPU CUDA IPC 互斥**：
   - 训练侧开 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 可控显存碎片，但 **vLLM sleep 模式 CuMem 分配器与 PPU CUDA IPC 均不兼容它**。
   - 拉起 vLLM 引擎子进程前、以及共卡 CUDA IPC 权重同步窗口内，必须临时摘除 `expandable_segments:True`。
3. **共卡 ZeRO-3 宿主机内存保护**：
   - 单机 2.0 TiB RAM 跑共卡训练必须开 `KERNEL_RL_ZERO_OFFLOAD=optimizer` + `KERNEL_RL_8BIT_CPU_ADAM=1`（关闭 8-bit CPU Adam 单机必 OOM）。
   - PyTorch 2.13 上 Qwen4Exp 梯度检查点须保持 `use_reentrant=True`（`non-reentrant` 遇 ZeRO-3 冻结参数会抛 `CheckpointError`）。

---

## 七、PPU 共卡死锁与多机通信避坑

1. **共卡同步必须用纯 CPU Gloo Barrier，严禁 NCCL Barrier**：
   - 因 PPU 无抢占式 MPS，训练 rank 在 NCCL barrier 中占卡自旋会直接饿死同卡的 vLLM worker，导致 `sleep/wake` 或 `ipc_load_weights` 死锁。
   - 共卡阶段切换一律走 CPU Gloo barrier，且 `reduce_tensor` 前先显式执行 `torch.cuda.synchronize(local_rank)`。
2. **Ulysses SP=8 + ZeRO-3 必须关闭异步预取**：
   - 设置 `KERNEL_RL_ZERO3_PREFETCH=0`，避免 PG0（ZeRO-3）与 PG1（Ulysses SP）双通信器并发流死锁。
3. **显式绑定多机网卡与 RoCE IB HCA**：
   - 容器内存在 `docker0` / `tunl0` / `nerdctl0` 虚拟网卡，必须显式配置：
     ```bash
     export GLOO_SOCKET_IFNAME=bond0
     export NCCL_SOCKET_IFNAME=bond0
     export TP_SOCKET_IFNAME=bond0
     export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5
     ```
   - 否则 Gloo 会因无法解析容器主机名回退 loopback 并阻塞 10–12 秒/rank（原生 `torchrun` 退出 `getfqdn()` 更会卡死 100–200s），多机应统一保证 `/etc/hosts` 映射并使用自定义分布式启动器。
4. **共卡权重同步走扁平单 Buffer CUDA IPC（18× 提速）**：
   - `expandable_segments:True` 下按参数逐个 `clone() + reduce_tensor()` 会触发数百次 `cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle` 驱动开销。ARL [controller.py](file:///root/workspace/ARL/arl/colocate/controller.py#L244-L284) 与 [worker_ops.py](file:///root/workspace/ARL/arl/colocate/worker_ops.py#L58-L106) 已默认启用单块 256B 对齐连续 buffer 打包（`KERNEL_RL_COLOCATE_FLAT_IPC=1`），每卡每组仅 1 个 IPC handle；PPU-ZW810E 跨进程实测 512 tensor（1 GiB）同步从 **`347.9 ms` 降至 `19.3 ms`（提速 18.0×）**。
   - **注意**：共卡 sleep 阶段保持 `kv_sleep` 仅 discard `kv_cache`（不 unmap 权重），避免 PPU 上 weight remap 后重放 CUDA Graph 段错误；同时 `vllm-sail` 明确 `use_custom_allreduce() -> False`，岛内 AllReduce 走 PCCL 内置 `pcclKernel_oneShotAllReduceKernel`（`7.5–12.5 us/call`）。

---

## 八、编译缓存与文件系统避坑

1. **严禁把 Triton / Inductor / vLLM 缓存写在 overlayfs 或共享 EFS**：
   - 容器根分区（`/root/.cache`、`/root/.triton`）为 overlayfs，多 TP worker 并发编译会直接报 `Errno 16 (Device or resource busy)`；多机直写 EFS 同样会锁冲突且极慢。
   - **正确做法**：全部指向节点本地高速盘 `/mnt/local_tmp/`（或 `/tmp/`）：
     ```bash
     export TRITON_CACHE_DIR=/mnt/local_tmp/triton_cache
     export TORCHINDUCTOR_CACHE_DIR=/mnt/local_tmp/inductor_cache
     export VLLM_CACHE_ROOT=/mnt/local_tmp/vllm_cache
     export TORCHINDUCTOR_SHAPE_PADDING=0
     ```
2. **利用 EFS 种子 tarball 消除冷编译耗时**：
   - NodeSched 临时作业容器退出后会清空 `/mnt/local_tmp`，无预热时每次冷启动重编耗时 3–5 分钟；通过 `_ns_compile_cache.sh` 启动时只读解压 EFS 种子包至本地盘（~1–2s），可兼顾零写冲突与秒级热启动。

---

## 九、vLLM 0.35 实测基线与上线核查清单

### 实测性能演进（40L Qwen4-35B-A3B，1×TP4，`FULL_AND_PIECEWISE` + `acext` E256 LUT，`util=0.65`，独立 KV，稳态纯解码口径）

| 场景（独立 KV） | 优化前基线 (`pf=4608/8192`) | + QSA Decode 调优 (`pf=4608/8192`) | ARL 新默认全套 (`pf=4608/8192`) | ARL 新默认 + 大 Prefill (`pf=9216/16384`) | 综合提升（vs 优化前基线） |
|---|---:|---:|---:|---:|---|
| 可用 KV Cache | `44.02 GiB` | `44.02 GiB` | **`44.23 GiB`** | `43.90 GiB` | HC-SP 降峰值激活，KV 几乎无损 |
| `16×32K` Prefill | `17,648.8 tok/s` (`29.2s`) | `17,634.0 tok/s` | `21,798.1 tok/s` (`23.7s`) | **`23,340.7 tok/s` (`22.1s`)** | **+32.2%**（省 7.1s） |
| `48×32K` Prefill | `17,698.6 tok/s` (`87.5s`) | `17,680.1 tok/s` | `21,870.0 tok/s` (`70.8s`) | **`23,412.0 tok/s` (`66.1s`)** | **+32.3%**（省 21.4s） |
| `75×16K` Prefill | `18,198.6 tok/s` (`66.5s`) | `18,190.0 tok/s` | `22,704.5 tok/s` (`53.3s`) | **`24,318.4 tok/s` (`49.7s`)** | **+33.6%**（省 16.7s） |
| `CONC=16, 32K` Decode | `1,528.3 tok/s` (`10.47 ms`) | **`1,530.3 tok/s` (`10.46 ms`)** | `1,507.0 tok/s` (`10.62 ms`) | `1,501.1 tok/s` (`10.66 ms`) | HC-SP 低并发 -1.8%（可关） |
| `CONC=48, 32K` Decode | `2,866.0 tok/s` (`16.75 ms`) | `2,925.3 tok/s` (`16.41 ms`) | **`2,930.9 tok/s` (`16.38 ms`)** | `2,921.3 tok/s` (`16.43 ms`) | **+2.3%**（`-0.37 ms/step`） |
| `CONC=75, 16K` Decode | `3,704.2 tok/s` (`20.25 ms`) | `3,749.8 tok/s` (`20.00 ms`) | `3,902.5 tok/s` (`19.22 ms`) | **`3,914.7 tok/s` (`19.16 ms`)** | **+5.7%**（`-1.09 ms/step`） |

> **关键补充实测**：
> - **Decode GPU 耗时拆解（`torch.profiler`，`acext` 基线）**：`CONC=16` 为 Dense GEMM（`acblas`+split-K）33.1%、MoE（`acext`）32.2%、QSA Decode 8.4%、PCCL One-Shot AllReduce 6.1%、HyperConnection 5.1%、GDN PLA 3.5%；`CONC=48` 为 MoE 36.0%、Dense GEMM 22.5%、QSA Decode 11.4%、HyperConnection 7.7%、PCCL 7.1%、GDN PLA 3.6%。
> - **RL 训练态开销**：开启 `KERNEL_RL_ROUTER_REPLAY=1` + `KERNEL_RL_SAMPLER_LOGPROBS_MODE=processed_logprobs`（248K 词表）对 Prefill 无影响，对 Decode 稳态引入约 **-4.2% ~ -4.9%** 开销（`CONC=48, 16K`: `16.26 -> 17.09 ms/step`）。
> - **落地提示**：部署新模型或重建镜像时，务必将对应的 `acext` LUT（如 `acext-luts-e256/*.ini`）合入镜像烘焙脚本，避免运行时回退到默认 heuristic。

### 调优上线前 8 项必查 Checklist
- [ ] `acext` 日志确认加载了当前模型与 TP 对应的 BF16 MoE LUT（无 `config not found`），且 `VLLM_SAIL_MOE_BACKEND=acext`、`VLLM_SAIL_DENSE_BF16_DEEPGEMM=0`
- [ ] 日志确认 `cudagraph_mode=FULL_AND_PIECEWISE` 且同时捕获了 `PIECEWISE` 与 `FULL` 图；长上下文/高并发场景确认已开启 `enable_hc_sp=True`
- [ ] 完整层数中英文 + 16K/32K greedy 校验通过（无全 `!` / 乱码）
- [ ] `prefill_tokens` 设为 `8×` 或 `16× block_size`（推荐 `4608/8192` 或 `9216/16384`）且满足 `block_size + decode_headroom`
- [ ] QSA Prefill + QSA Decode 定制优化均已生效（长上下文 Prefill `≥ 22K tok/s`，无运行期 `_qsa_mqa`/`_qsa_sparse_paged_gqa_splitk` JIT 告警）
- [ ] `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `VLLM_CACHE_ROOT` 全部指向本地盘而非 `/root/` 或 EFS
- [ ] 共卡场景下 vLLM 子进程与 IPC 窗口已摘除 `expandable_segments:True`，开启 `KERNEL_RL_COLOCATE_FLAT_IPC=1`，且阶段同步走 Gloo barrier
- [ ] 多机已显式绑定 `GLOO/NCCL/TP_SOCKET_IFNAME=bond0` 与 `NCCL_IB_HCA`

---

## 十、进阶优化路线与实测追踪

> 以下记录在基础调优之外的进阶优化方向及其在 PPU-ZW810E（40L `Qwen4-35B-A3B`，1×TP4）上的实测结论与代码落地状态。

### 优化总览表

| 编号 | 优先级 | 维度 | 优化项 | 关键开关 / 抓手 | 状态与实测结论 |
|---|---|---|---|---|---|
| OPT-1a | P0 | 推理算子 | `VLLM_SAIL_MOE_BACKEND=acext` + `VLLM_GDN_DECODE_KERNEL=pla` + 排除 `DENSE_BF16_DEEPGEMM` / `EP=4` | [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L276-L286) | **已落地**：默认 `acext` 省 21s warmup；`pla` 优于 `cuda` (+1.6%–2.3%)；`DENSE_BF16_DEEPGEMM=1` 崩溃且慢 2×（禁用）；`EP=4` 慢 2%–9.5%（禁用）；PPU 无 CustomAllReduce，走 PCCL One-Shot |
| OPT-1b | P0 | 推理算子 | **QSA Decode PPU-ZW810E 定制 Triton 调度表**（Split-K + Indexer） | [qwen4_qsa_prefill.py](file:///root/workspace/ARL/arl/models/qwen4_qsa_prefill.py#L925-L1110)（`KERNEL_RL_QSA_DECODE_OPT=1`） | **已落地**：微基准 Split-K +24%–31%（`B≤16`）、Indexer +17%–43%（`B=16..96`）；40L 端到端 `CONC=48/75` Decode +1.2%–2.1%，零 JIT 毛刺 |
| OPT-1c | P0 | 并行/Prefill | **HyperConnection + PLE Sequence Parallel（`enable_hc_sp=True`）+ 大 Prefill 预算（`9216/16384`）** | [sampling.py](file:///root/workspace/ARL/arl/models/sampling.py#L263-L274)（`KERNEL_RL_ENABLE_HC_SP=1`） | **已落地**：单开 `enable_hc_sp` 让 Prefill **+24%–25%**、KV +0.21 GiB；叠加 `9216/16384` Prefill **+32%–34%**（`23.4K–24.3K tok/s`），`CONC=75` Decode 综合 **+5.7%** |
| OPT-2 | P0 | 低/中并发 Decode | 原生 MTP 投机解码 | `KERNEL_RL_MTP_TOKENS`、`KERNEL_RL_PRESERVE_MTP=1` | **暂缓**（按需求当前不优先考虑 MTP） |
| OPT-3 | P1 | 内存与图捕获 | PLE NUMA 绑定（`taskset`）+ `engram_config.use_thp` / `dp_shared_memory` | `taskset`、`KERNEL_RL_ENGRAM_CONFIG` | **已实测**：内核 THP 已默认 `[always]`，单副本开 `use_thp` 无额外收益；无 `numactl` 时按 4-GPU 岛用 `taskset` 绑本地 NUMA 即可；多副本 `dp_shared_memory` 待 4×TP4 满机压测 |
| OPT-4 | P1 | 推理/RL 内存 | 多模态纯文本裁剪 + 248K 词表 `router_replay`/`processed_logprobs` 开销剖析 + `enable_batch_sharded_sampling` 探查 | `language_model_only=True`、`KERNEL_RL_ROUTER_REPLAY` | **已实测**：`language_model_only=True` 已默认生效；RL 态 `router_replay + processed_logprobs` 引入 ~4.2%–4.9% Decode 开销；`enable_batch_sharded_sampling` 暂不支持 `Qwen4ExpForCausalLM`（缺 `compute_logits_local`） |
| OPT-5 | P1 | 量化加速 | W8A8/INT8 在线量化推理同步（复用 `acext` 已有 `int8/w8a8` LUT）与 KV Cache 量化 | `quantization`、`kv_cache_dtype`、`sampling_replay` KL 监控 | `待评估`（需结合 RL 训推 KL 漂移验证） |
| OPT-6 | P1 | RL 系统级 | Prefix Cache 亲和路由（同题 G 条采样汇聚单副本）+ 长尾治理（LPT + Tail Carry-over） | `MultiSamplingEngine.select_replica(affinity_key=...)`、rollout 调度 | `待评估`（ARL 已具备轨迹级 `affinity_key` 与 tail-extra carry-over，可进一步做同题组级汇聚） |
| OPT-7 | P1 | 共卡切换同步 | **扁平单 Buffer CUDA IPC 权重同步**（每卡每组 1 次 IPC handle） | [controller.py](file:///root/workspace/ARL/arl/colocate/controller.py#L244-L284)、[worker_ops.py](file:///root/workspace/ARL/arl/colocate/worker_ops.py#L58-L106)（`KERNEL_RL_COLOCATE_FLAT_IPC=1`） | **已落地**：512 tensor（1 GiB）跨进程 CUDA IPC 从 **`347.9ms -> 19.3ms`（18.0×）**，位精确校验通过 |
| OPT-8 | P2 | 训练侧 | Varlen Sequence Packing + 248K 词表 Chunked/Fused Cross-Entropy + Selective Checkpointing | [training_client.py](file:///root/workspace/ARL/arl/models/training_client.py#L150-L180)（已有 `KERNEL_RL_PACK_TOKENS` 与 chunked logits） | `待评估`（可进一步调研 selective activation checkpointing 降重算） |

> **NodeSched (`ns`) 提交自动适配说明**：[4d_train_qwen4_35b_a3b_meta_ns.sh](file:///root/workspace/ARL/script/4d_train_qwen4_35b_a3b_meta_ns.sh)、[4d_train_qwen4_35b_a3b_multinode.sh](file:///root/workspace/ARL/script/4d_train_qwen4_35b_a3b_multinode.sh)、[4c_train_qwen38_flash_next_meta_ns.sh](file:///root/workspace/ARL/script/4c_train_qwen38_flash_next_meta_ns.sh) 与 [eval_async_ns.sh](file:///root/workspace/ARL/script/eval_async_ns.sh) 已同步适配上述优化（4d 默认 `prefill_tokens=9216 / prefill_batch_tokens=16384`，`_ensure_container_deps` 自动兜底检查/补齐 `acext` E256 BF16 LUT，默认 export `VLLM_PLUGINS=ppu` / `VLLM_USE_FLASHINFER_SAMPLER=0` / `VLLM_SAIL_MOE_BACKEND=acext`，并将 `KERNEL_RL_ENABLE_HC_SP` / `KERNEL_RL_QSA_DECODE_OPT` / `KERNEL_RL_COLOCATE_FLAT_IPC` / `VLLM_SAIL_MOE_BACKEND` 纳入 `ns submit -e` 透传白名单）。
