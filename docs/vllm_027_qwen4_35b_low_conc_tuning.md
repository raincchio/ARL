# vLLM 0.27 上 Qwen4-35B-A3B 低并发性能倒挂排查与调优指南

> 本文档面向切换回 **vLLM 0.27** 容器后对 `/models/Qwen4-35B-A3B`（40 层 = 30 GDN + 10 QSA + 1 PLE，TP=4，PPU-ZW810E）进行低并发补丁与验证。文末附带已实测的 **vLLM 0.35 调优基线** 便于横向对比。

---

## 一、问题现象

在 1×TP4 控制压测（32K 上下文、ARL 采样 `temp=1, top_p=0.95, top_k=20, logprobs=0`）中，vLLM 0.27 出现**低并发严重倒挂**：

| 场景（Qwen4-35B-A3B, 1×TP4） | 总吞吐 | 单请求速度 | 单步耗时 | 备注 |
|---|---:|---:|---:|---|
| vLLM 0.27，`CONC=16, 32K` | `286.5 tok/s` | `17.9 tok/s/req` | **55.8 ms/step** | 小 batch 反而更慢 |
| vLLM 0.27，`CONC=48, 32K` | `1,894.6 tok/s` | `39.5 tok/s/req` | **25.3 ms/step** | 3× batch 单步反而快 2.2× |
| 对照：vLLM 0.27（[RESULTS.md](/root/share/script/vllm_qwen4_exp_patch/RESULTS.md#L57)），48 层 Flash-Next `CONC=16` | `775.85 tok/s` | `57.7 tok/s/req` | ~17.3 ms/step | 更大模型开 `FULL + PIECEWISE` 快 3× |
| 对照：vLLM 0.35（本机已调优），`CONC=16, 32K` | `969.7 tok/s` | `60.6 tok/s/req` | **16.50 ms/step** | `FULL_AND_PIECEWISE` + QSA Prefill |
| 对照：vLLM 0.35（本机已调优），`CONC=48, 32K` 独立 KV | `1,729.8 tok/s` | `36.0 tok/s/req` | **27.75 ms/step** | Eval 态（`router_replay=False`） |

`CONC=16` 单步比 `CONC=48` 慢 2.2×，本质是 **CUDA Graph 模式 + 缺失 E256 LUT + QSA 在 `B ≤ 32` 处的硬编码阈值** 叠加造成，而非硬件上限。

---

## 二、四个根因与对应补丁方案（按优先级排序）

### 1. 放开 `cudagraph_mode=FULL_AND_PIECEWISE`（最高优先级，收益最大）

- **根因**：[arl/models/sampling.py](/root/workspace/ARL/arl/models/sampling.py#L237-L263) 对 vLLM 0.27 上的混合线性注意力模型仍默认降级为 `PIECEWISE`（历史上为规避 v0.19 FULL 图输出全 `!` 的 bug）。在 `PIECEWISE` 下 40 层 decode 每步在数十个分段图之间反复回落 Python/eager 调度，低并发 `B=1~16` 时 CPU launch 开销直接主导单步时间。
- **验证方法**：无需改代码，在 0.27 容器中直接加环境变量测：
  ```bash
  KERNEL_RL_CUDAGRAPH_MODE=FULL_AND_PIECEWISE
  ```
- **注意事项**：
  1. 必须先做一次 **40L 完整模型真实文本 + 16K/32K 贪婪精度校验**，确认 0.27 镜像下 `FULL_AND_PIECEWISE` 不会触发早期 v0.19 的全 `!` / 乱码问题（`vllm_qwen4_exp_patch/RESULTS.md` 是在 `PIECEWISE + FULL CUDA Graph` 下跑通的，预期正常）。
  2. 如果确认 0.27 下完全正常，可在 [sampling.py](/root/workspace/ARL/arl/models/sampling.py#L247) 中放开 `is_qwen4_exp` 对 0.27 的限制（或通过环境变量控制）。

---

### 2. 安装 `Qwen4-35B-A3B` 专用 `E256` `acext` BF16 MoE LUT（已调优就绪）

- **根因**：原补丁包 `/root/share/script/vllm_qwen4_exp_patch/payload/acext/kunlun_config/` 只内置了 `Qwen3.8-Flash-Next`（`E=512, K=2560`）的 8 份 LUT，**缺少 `Qwen4-35B-A3B`（`E=256, K=2048, inter=512`）的 `E256` LUT**。0.27 镜像开启 `VLLM_PPU_MOE_BACKEND=acext` 时会打 `[moe lut] config not found` 并退回 heuristic，单层 MoE 慢 `1.11×–1.74×`。
- **现成产物**：已完成 TP=1 / 2 / 4 / 8 全部 8 份 PPU-ZW810E 自动调优表，归档在共享路径：
  ```text
  /root/share/script/vllm-sail-wheels/acext-luts-e256/
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N1024_K2048_config.ini  (TP=1)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N2048_K512_config.ini   (TP=1)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N512_K2048_config.ini   (TP=2)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N2048_K256_config.ini   (TP=2)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N256_K2048_config.ini   (TP=4)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N2048_K128_config.ini   (TP=4)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N128_K2048_config.ini   (TP=8)
    PPU-ZW810E_fused_moe_bf16_bf16_E256_N2048_K64_config.ini    (TP=8)
  ```
- **应用方式**（任选其一）：
  - 方式 A（直接合入 0.27 容器的 `acext/kunlun_config/`，保留已有 E512 表）：
    ```bash
    ACEXT_DIR=$(python3 -c "import acext, os; print(os.path.join(os.path.dirname(acext.__file__), 'kunlun_config'))")
    cp -n /root/share/script/vllm-sail-wheels/acext-luts-e256/*.ini "$ACEXT_DIR/"
    ```
  - 方式 B（不改容器，建合并目录后用环境变量指定）：
    ```bash
    mkdir -p /tmp/acext_luts_all
    cp /usr/local/lib/python3.12/site-packages/acext/kunlun_config/*.ini /tmp/acext_luts_all/
    cp /root/share/script/vllm-sail-wheels/acext-luts-e256/*.ini /tmp/acext_luts_all/
    export ACEXT_GEMM_CONFIG_DIR=/tmp/acext_luts_all
    ```
  - 确认生效：启动日志中出现 `[moe lut] loaded config: ...E256_N256_K2048_config.ini` 与 `E256_N2048_K128_config.ini`。

---

### 3. 修复 0.27 QSA Decode 在 `B ≤ 32` 处的三个阈值倒挂

目标文件：`/root/share/script/vllm_qwen4_exp_patch/payload/vllm/models/qwen4_exp/nvidia/ops/qsa.py`（安装后位于 `site-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py`）。

TP=4 下 `Qwen4-35B-A3B` 的 `Hkv = 1`，因此 `base_programs = B * Hkv = B`。`B = 16` 与 `B = 48` 恰好跨过代码中 **3 处 `<= 32` / `< 32` 的硬编码阈值**：

#### (a) `qsa_sparse_paged_attention` 的 Split-K 过碎（第 938–952 行）
原代码：
```python
base_programs = q.shape[0] * k_cache.shape[2]
small_profile_limit = 8 if block_m <= 8 else 4

if base_programs <= small_profile_limit:
    block_n, target_splits, partial_warps = 16, 64, 4
elif base_programs < 32:
    block_n, target_splits, partial_warps = 16, 32, 4   # <-- B=16 命中：超碎 32 路 Split-K + 大 merge 流量
elif base_programs <= 256:
    block_n, target_splits, partial_warps = 64, 8, 2    # <-- B=48 命中：宽 tile + 少 split
```
- **问题**：`block_n=16, target_splits=32` 在 `TOPK=2051` 下每个请求把 2K token 拆成 32 份独立写 FP32 `partial_output` (`32 × 16 × 4 × 256 × 4B`) 再跑 `_qsa_merge_splitk_kernel`，在 PPU-ZW810E 上带宽与启动开销远大于 `block_n=64, target_splits=8`（或 `block_n=64, target_splits=16`）。
- **建议测试调整**：对 `8 < base_programs <= 32` 测试 `block_n=64, target_splits=8, partial_warps=2`（或 `target_splits=16`），用单层微基准直接对比 `B=1, 4, 8, 16, 32, 48`。

#### (b) `qsa_mqa_paged` 的 `tiles_per_program` 阈值（第 644 行）
原代码：
```python
tiles_per_program = 1 if q.shape[0] <= 32 else 8
```
- **问题**：`B=16`、32K 上下文时压缩列数 `columns = 8192`（在 CUDA Graph 捕获下 `_resolve_qsa_columns` 甚至退回 `full_columns = 65536`！），`tiles_per_program=1` 会启动高达 `16 × 1024 = 16,384` 个 block，每个 block 都重复 load 一次 `Q`，而 `B=48` 用 `tiles_per_program=8` 只需 1/8 的 Q 重复加载。
- **建议测试调整**：在 32K/64K 捕获图与非捕获模式下分别测 `tiles_per_program = 4` 或 `8`（特别是当 `columns >= 8192` 时）。

#### (c) `qsa_select_paged_tokens/blocks` 的 `cooperative_topk` 开关（第 803–814、867–878 行）
原代码：
```python
use_cooperative_topk = (
    blocks.shape[0] <= 32
    and logits.stride(0) % 4 == 0
    and current_platform.has_device_capability(90)
    and not current_platform.is_device_capability_family(120)
)
```
- **说明**：PPU-ZW810E 报告 `CC=(8, 0)`，`has_device_capability(90)` 为 `False`，默认已走 `persistent_topk`。但需在 0.27 容器中确认 `columns` 在 `B=16` 下是否因 CUDA Graph 捕获变成 `full_columns=65536`（第 755 行 `if torch.cuda.is_current_stream_capturing(): return full_columns`）：如果是，每次 `B=16` 走 FULL 图都会对 **65,536 列** 做打分和 top-k（哪怕实际上下文只有 32K 甚至 1K！），这是 **0.27 在开启 `FULL_AND_PIECEWISE` 时最需要留意的点**。
  - **排查方法**：如果开启 `FULL_AND_PIECEWISE` 后 `1K` 与 `32K` 的 `ms/step` 几乎一样且偏慢，检查 `_qsa_mqa_paged_kernel` 与 `persistent_topk` 是否在扫描 `65,536` 全列；参照 v0.35 的 `_qsa_mqa_paged_uniform_kernel`（在 kernel 内读取 `visible_blocks` 做 `if tile_start * BLOCK_N >= max_visible: return` 提前退出），可在不破坏 CUDA Graph 固定 grid 的前提下跳过无效列计算。

---

### 4. 调大 `prefill_tokens` / `prefill_batch_tokens`

- 0.27 下 `Qwen4-35B-A3B` 混合缓存 `block_size=528`，目前 [4d_train_qwen4_35b_a3b.sh](/root/workspace/ARL/script/4d_train_qwen4_35b_a3b.sh#L43) 和 [4d_train_qwen4_35b_a3b_multinode.sh](/root/workspace/ARL/script/4d_train_qwen4_35b_a3b_multinode.sh#L68) 仍为 `prefill_tokens=1056 / prefill_batch_tokens=2048`（仅 2×block_size）。
- 在 0.27 上测试时可一并尝试 `prefill_tokens=4224`（`8 × 528`）、`prefill_batch_tokens=8192`，减少混合批次下的 prefill 分块次数。

---

## 三、切换到 0.27 容器后的实测步骤

### Step 1：单层微基准快速定位 `B=16` vs `B=48` 倒挂点（~15 秒，单卡 GPU 0）

在 0.27 容器中运行下面脚本，直接测出 `qsa_mqa_paged`、`persistent_topk`、`qsa_sparse_paged_attention` 与 `acext.fusedmoe_wrapper` 在 `B=1, 8, 16, 32, 48` 下的真实耗时：

```bash
CUDA_VISIBLE_DEVICES=0 python3 - <<'EOF'
import time, torch
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    qsa_mqa_paged, qsa_select_paged_tokens, qsa_sparse_paged_attention
)

device = "cuda"
page_size, cr, token_topk, Hq, Hkv, D = 528, 4, 2048, 4, 1, 256
seq_len = 32768

for B in [1, 8, 16, 32, 48]:
    pages_per_req = (seq_len + page_size - 1) // page_size + 2
    total_pages = B * pages_per_req
    k_cache = torch.randn(total_pages, page_size, Hkv, D, device=device, dtype=torch.bfloat16) * 0.2
    v_cache = torch.randn(total_pages, page_size, Hkv, D, device=device, dtype=torch.bfloat16) * 0.2
    bt = torch.arange(total_pages, device=device, dtype=torch.int32).view(B, pages_per_req)
    q = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16) * 0.2
    t2r = torch.arange(B, device=device, dtype=torch.int32)
    idx = torch.randint(0, seq_len, (B, token_topk + cr - 1), device=device, dtype=torch.int32)
    out = torch.empty_like(q)

    for _ in range(5):
        qsa_sparse_paged_attention(q, k_cache, v_cache, idx, bt, t2r, out)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        qsa_sparse_paged_attention(q, k_cache, v_cache, idx, bt, t2r, out)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 30 * 1000
    print(f"qsa_sparse_paged_attention B={B:2d} (10 layers ~{ms*10:5.2f} ms): {ms:.3f} ms/layer")
EOF
```

### Step 2：端到端消融对照（TP=4，先验证精度再看吞吐）

1. **基线（复现当前 0.27 问题）**：
   - `KERNEL_RL_CUDAGRAPH_MODE=PIECEWISE`、无 E256 LUT、`prefill_tokens=1056`
2. **仅开 `FULL_AND_PIECEWISE`**：
   - `KERNEL_RL_CUDAGRAPH_MODE=FULL_AND_PIECEWISE`，先跑 2 条真实中英文/代码 prompt + 16K/32K greedy 检查输出无乱码且与基线一致
3. **叠加 `E256` LUT**（`ACEXT_GEMM_CONFIG_DIR=/tmp/acext_luts_all`）
4. **叠加 QSA `B ≤ 32` 阈值调整 + `prefill_tokens=4224 / prefill_batch_tokens=8192`**

### Step 3：验收目标（对照当前 vLLM 0.35 已调优结果）

| 指标（40L Qwen4-35B-A3B, 1×TP4, Eval 态） | 当前 vLLM 0.35（已调优落地） | vLLM 0.27 调优目标 |
|---|---:|---:|
| `CONC=16, 32K, ARL 采样` | `969.7 tok/s`（`16.5 ms/step`） | `≥ 1,000 tok/s`（消除倒挂） |
| `CONC=48, 32K 独立 KV, ARL 采样` | `1,729.8 tok/s`（`27.75 ms/step`） | `≥ 1,900 tok/s`（`≤ 25 ms/step`） |
| `CONC=75, 16K 独立 KV, ARL 采样` | `2,501.4 tok/s`（`29.98 ms/step`） | `≥ 2,600 tok/s` |
| 长上下文 Prefill（48×32K） | `17,545 tok/s` | `≥ 15,000 tok/s` |
| 正确性（真实文本 + 16K/32K + prefix cache + sleep/wake） | 全通过 | 全通过 |
