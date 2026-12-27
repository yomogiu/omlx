# SPDX-License-Identifier: Apache-2.0
"""Row-exact Inkling 2 verification matching MLX's one- and two-pass SDPA."""

from __future__ import annotations

import os
from functools import cache

import mlx.core as mx

# Lightning MTP copy blocks verify up to 16 rows.
MAX_ROWS = 16
# Rows one simdgroup carries; more cost occupancy on M1-class GPUs.
SHARED_MAX_ROWS = 4
_TK = 4

# MLX 0.32.5 sdpa_vector reduces 32 interleaved key stripes in lane order.
# Two stripes per SIMD group keep the launch below the M2 thread limit.
_SHORT = r"""
    const int head = threadgroup_position_in_grid.x;
    const int first = 2 * threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int group = simdgroup_index_in_threadgroup;
    const int rows = q_shape[2];
    const int count = min(2, rows - first);
    const int n = k_shape[2] - rows + first + 1;
    const int kv = head / 3;
    float4 query[2];
    float4 acc[2][2] = {};
    float sums[2][2] = {};
    float peaks[2][2];
    const device T* bias[2];
    for (int r = 0; r < 2; ++r) {
        const int row = min(first + r, rows - 1);
        const int qi = head * q_strides[1] + row * q_strides[2];
        for (int j = 0; j < 4; ++j) {
            query[r][j] = scale[0] * float(q[qi + (lane * 4 + j) * q_strides[3]]);
        }
        bias[r] = rel + row * rel_strides[1] + head * rel_strides[2];
        peaks[r][0] = group == 0
            ? float(sink[row * sink_strides[1] + head * sink_strides[2]])
            : Limits<float>::finite_min;
        sums[r][0] = group == 0 ? 1.0f : 0.0f;
        peaks[r][1] = Limits<float>::finite_min;
    }
    for (int p = 0; p < 2; ++p) {
        for (int i = group + 16 * p; i < n + count - 1; i += 32) {
            const int ki = kv * k_strides[1] + i * k_strides[2];
            const int vi = kv * v_strides[1] + i * v_strides[2];
            float4 key, value;
            for (int j = 0; j < 4; ++j) {
                key[j] = float(k[ki + (lane * 4 + j) * k_strides[3]]);
                value[j] = float(v[vi + (lane * 4 + j) * v_strides[3]]);
            }
            for (int r = 0; r < 2; ++r) {
                const int dist = n + r - 1 - i;
                if (r >= count || dist < 0) continue;
                const T m = bias[r][dist * rel_strides[3]];
                if (!(m >= Limits<T>::finite_min)) continue;
                float score = 0;
                for (int j = 0; j < 4; ++j) {
                    score += query[r][j] * key[j];
                }
                score = simd_sum(score) + float(m);
                const float peak = max(peaks[r][p], score);
                const float keep = fast::exp(peaks[r][p] - peak);
                const float add = fast::exp(score - peak);
                sums[r][p] = sums[r][p] * keep + add;
                acc[r][p] = acc[r][p] * keep + add * value;
                peaks[r][p] = peak;
            }
        }
    }
    threadgroup float4 partial[32 * 33];
    threadgroup float2 stats[32];
    for (int r = 0; r < count; ++r) {
        for (int p = 0; p < 2; ++p) {
            const int stripe = group + 16 * p;
            partial[lane * 33 + stripe] = acc[r][p];
            if (lane == 0) stats[stripe] = float2(peaks[r][p], sums[r][p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 stat = stats[lane];
        const float factor = fast::exp(stat.x - simd_max(stat.x));
        const float denom = simd_sum(stat.y * factor);
        for (int p = 0; p < 2; ++p) {
            const int col = group + 16 * p;
            const float4 weighted = partial[col * 33 + lane] * factor;
            const int offset = ((first + r) * 24 + head) * 128 + col * 4;
            for (int j = 0; j < 4; ++j) {
                const float sum = simd_sum(weighted[j]);
                if (lane == 0) out[offset + j] = T(denom == 0 ? sum : sum / denom);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@cache
def _short_kernel():
    return mx.fast.metal_kernel(
        name="omlx_inkling2_verify_sdpa_short",
        input_names=["q", "k", "v", "rel", "sink", "scale"],
        output_names=["out"],
        source=_SHORT,
        ensure_row_contiguous=False,
    )


@cache
def _short_supported() -> bool:
    return (
        mx.__version__ == "0.32.5"
        and mx.device_info()["device_name"] == "Apple M2 Max"
    )


_PASS1 = r"""
    constexpr int BD = 32;
    constexpr int QK = D / BD;
    constexpr int VP = V / BD;
    const int kv_head = int(threadgroup_position_in_grid.x);
    const int batch = int(threadgroup_position_in_grid.y);
    const int block = int(threadgroup_position_in_grid.z) / L;
    const int g = int(thread_position_in_threadgroup.y);
    const int row = int(threadgroup_position_in_grid.z) % L;
    const uint lane = thread_index_in_simdgroup;
    const int qh = GQA * kv_head + g;

    const int n_keys = rows_n[row];
    const int lo = rows_lo[row];

    const device T* qp = q + batch * q_strides[0] + qh * q_strides[1] +
        row * q_strides[2] + int(lane) * QK * q_strides[3];
    const device T* keys = k + batch * k_strides[0] + kv_head * k_strides[1] +
        (lo + block) * k_strides[2] + int(lane) * QK * k_strides[3];
    const device T* values = v + batch * v_strides[0] + kv_head * v_strides[1] +
        (lo + block) * v_strides[2] + int(lane) * VP * v_strides[3];
    const device T* relp = rel + batch * rel_strides[0] + row * rel_strides[1] +
        qh * rel_strides[2];
    const int rel_step = rel_strides[3];

    const int o_row = (batch * HQ + qh) * L + row;
    device T* out = partials + o_row * BLOCKS * V + block * V + int(lane) * VP;

    float qv[QK];
    float o[VP] = {0};
    for (int i = 0; i < QK; i++) {
      qv[i] = scale[0] * float(qp[i * q_strides[3]]);
    }

    float max_score = Limits<float>::finite_min;
    float sum_exp_score = 0;
    if (block == 0) {
      max_score = static_cast<float>(sink[batch * sink_strides[0] +
          row * sink_strides[1] + qh * sink_strides[2]]);
      sum_exp_score = 1;
    }

    const int stride_k_tok = BLOCKS * int(k_strides[2]);
    const int stride_v_tok = BLOCKS * int(v_strides[2]);

    int i = block;
    for (; i + (TK - 1) * BLOCKS < n_keys; i += BLOCKS * TK) {
      T k_reg[TK][QK];
      T v_reg[TK][VP];
      for (int t = 0; t < TK; t++) {
        const device T* kp = keys + t * stride_k_tok;
        for (int j = 0; j < QK; j++) {
          k_reg[t][j] = kp[j * k_strides[3]];
        }
      }
      for (int t = 0; t < TK; t++) {
        const device T* vp = values + t * stride_v_tok;
        for (int j = 0; j < VP; j++) {
          v_reg[t][j] = vp[j * v_strides[3]];
        }
      }
      for (int t = 0; t < TK; t++) {
        const int ii = i + t * BLOCKS;
        const int d = n_keys - 1 - ii;
        const T m = d < R ? relp[d * rel_step] : T(0);
        if (m >= Limits<T>::finite_min) {
          float score = 0;
          for (int j = 0; j < QK; j++) {
            score += qv[j] * static_cast<float>(k_reg[t][j]);
          }
          score = simd_sum(score);
          score += static_cast<float>(m);
          float new_max = max(max_score, score);
          float factor = fast::exp(max_score - new_max);
          float exp_score = fast::exp(score - new_max);
          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + exp_score;
          for (int j = 0; j < VP; j++) {
            o[j] = o[j] * factor + exp_score * static_cast<float>(v_reg[t][j]);
          }
        }
      }
      keys += TK * stride_k_tok;
      values += TK * stride_v_tok;
    }
    for (; i < n_keys; i += BLOCKS) {
      const int d = n_keys - 1 - i;
      const T m = d < R ? relp[d * rel_step] : T(0);
      if (m >= Limits<T>::finite_min) {
        float score = 0;
        for (int j = 0; j < QK; j++) {
          score += qv[j] * keys[j * k_strides[3]];
        }
        score = simd_sum(score);
        score += m;
        float new_max = max(max_score, score);
        float factor = fast::exp(max_score - new_max);
        float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < VP; j++) {
          o[j] = o[j] * factor + exp_score * values[j * v_strides[3]];
        }
      }
      keys += stride_k_tok;
      values += stride_v_tok;
    }

    if (lane == 0) {
      sums[o_row * BLOCKS + block] = sum_exp_score;
      maxs[o_row * BLOCKS + block] = max_score;
    }
    for (int j = 0; j < VP; j++) {
      out[j] = static_cast<T>(o[j]);
    }
"""

# Full-attention visits: one simdgroup per query head takes RPS rows and loads
# each key once for all of them. Per row it repeats pass 1 step for step, so
# the partials keep the same bits.
_PASS1_SHARED = r"""
    constexpr int BD = 32;
    constexpr int QK = D / BD;
    constexpr int VP = V / BD;
    const int kv_head = int(threadgroup_position_in_grid.x);
    const int batch = int(threadgroup_position_in_grid.y);
    constexpr int GROUPS = (L + RPS - 1) / RPS;
    const int block = int(threadgroup_position_in_grid.z) / GROUPS;
    const int g = int(thread_position_in_threadgroup.y);
    const uint lane = thread_index_in_simdgroup;
    const int qh = GQA * kv_head + g;
    const int base = int(threadgroup_position_in_grid.z) % GROUPS * RPS;
    const int count = min(RPS, L - base);

    const device T* keys = k + batch * k_strides[0] + kv_head * k_strides[1] +
        block * k_strides[2] + int(lane) * QK;
    const device T* values = v + batch * v_strides[0] + kv_head * v_strides[1] +
        block * v_strides[2] + int(lane) * VP;
    const int stride_k_tok = BLOCKS * int(k_strides[2]);
    const int stride_v_tok = BLOCKS * int(v_strides[2]);

    float qv[RPS][QK];
    float o[RPS][VP];
    float max_score[RPS];
    float sum_exp_score[RPS];
    int n_keys[RPS];
    const device T* relp[RPS];
    for (int r = 0; r < RPS; r++) {
      const int row = min(base + r, L - 1);
      const device T* qp = q + batch * q_strides[0] + qh * q_strides[1] +
          row * q_strides[2] + int(lane) * QK;
      for (int i = 0; i < QK; i++) {
        qv[r][i] = scale[0] * float(qp[i]);
      }
      for (int j = 0; j < VP; j++) {
        o[r][j] = 0;
      }
      max_score[r] = Limits<float>::finite_min;
      sum_exp_score[r] = 0;
      if (block == 0) {
        max_score[r] = static_cast<float>(sink[batch * sink_strides[0] +
            row * sink_strides[1] + qh * sink_strides[2]]);
        sum_exp_score[r] = 1;
      }
      // Padding slots of a short last group get no keys.
      n_keys[r] = base + r < L ? rows_n[row] : 0;
      relp[r] = rel + batch * rel_strides[0] + row * rel_strides[1] +
          qh * rel_strides[2];
    }
    const int n_max = n_keys[count - 1];

#define OMLX_ROWS_UPDATE(KR, VR, II)                                         \
      for (int r = 0; r < RPS; r++) {                                       \
        if ((II) < n_keys[r]) {                                             \
          const int d = n_keys[r] - 1 - (II);                               \
          const T m = d < R ? relp[r][d] : T(0);                            \
          if (m >= Limits<T>::finite_min) {                                 \
            float score = 0;                                                \
            for (int j = 0; j < QK; j++) {                                  \
              score += qv[r][j] * static_cast<float>(KR[j]);                \
            }                                                               \
            score = simd_sum(score);                                        \
            score += static_cast<float>(m);                                 \
            float new_max = max(max_score[r], score);                       \
            float factor = fast::exp(max_score[r] - new_max);               \
            float exp_score = fast::exp(score - new_max);                   \
            max_score[r] = new_max;                                         \
            sum_exp_score[r] = sum_exp_score[r] * factor + exp_score;       \
            for (int j = 0; j < VP; j++) {                                  \
              o[r][j] = o[r][j] * factor + exp_score * static_cast<float>(VR[j]); \
            }                                                               \
          }                                                                 \
        }                                                                   \
      }

    for (int i = block; i < n_max; i += BLOCKS) {
      T kr[QK];
      T vr[VP];
      for (int j = 0; j < QK; j++) {
        kr[j] = keys[j];
      }
      for (int j = 0; j < VP; j++) {
        vr[j] = values[j];
      }
      OMLX_ROWS_UPDATE(kr, vr, i)
      keys += stride_k_tok;
      values += stride_v_tok;
    }
#undef OMLX_ROWS_UPDATE

    for (int r = 0; r < count; r++) {
      const int o_row = (batch * HQ + qh) * L + base + r;
      if (lane == 0) {
        sums[o_row * BLOCKS + block] = sum_exp_score[r];
        maxs[o_row * BLOCKS + block] = max_score[r];
      }
      device T* out = partials + o_row * BLOCKS * V + block * V + int(lane) * VP;
      for (int j = 0; j < VP; j++) {
        out[j] = static_cast<T>(o[r][j]);
      }
    }
"""


# sdpa_vector_2pass_2 over (batch * head, row).
_PASS2 = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = D / BD;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int blocks = n_blocks[0];
    float o[EPT] = {0};
    threadgroup float outputs[BN * BD];

    const int head_idx = int(threadgroup_position_in_grid.x);
    const int q_seq_idx = int(threadgroup_position_in_grid.y);
    const int q_offset = head_idx * L + q_seq_idx;
    const device T* pp = partials + q_offset * blocks * D + simd_gid * D +
        simd_lid * EPT;
    const device float* sp = sums + q_offset * blocks;
    const device float* mp = maxs + q_offset * blocks;
    device T* op = out + (q_seq_idx * HQ + head_idx) * D + simd_gid * EPT;

    float sum_exp_score = 0.0;
    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < blocks / BN; ++b) {
      max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < blocks / BN; ++b) {
      float factor = fast::exp(mp[simd_lid + BN * b] - max_score);
      sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < blocks / BN; ++b) {
      float factor = fast::exp(mp[simd_gid] - max_score);
      for (int i = 0; i < EPT; i++) {
        o[i] += factor * static_cast<float>(pp[i]);
      }
      mp += BN;
      sp += BN;
      pp += BN * D;
    }
    for (int i = 0; i < EPT; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
      for (int i = 0; i < EPT; i++) {
        op[i] = static_cast<T>(o[i]);
      }
    }
"""


@cache
def _pass1():
    return mx.fast.metal_kernel(
        name="omlx_inkling2_verify_sdpa_pass1",
        input_names=["q", "k", "v", "rel", "sink", "rows_n", "rows_lo", "scale"],
        output_names=["partials", "sums", "maxs"],
        source=_PASS1,
        ensure_row_contiguous=False,
    )


@cache
def _pass1_shared():
    return mx.fast.metal_kernel(
        name="omlx_inkling2_verify_sdpa_pass1_shared",
        input_names=["q", "k", "v", "rel", "sink", "rows_n", "scale"],
        output_names=["partials", "sums", "maxs"],
        source=_PASS1_SHARED,
        ensure_row_contiguous=False,
    )


@cache
def _pass2():
    return mx.fast.metal_kernel(
        name="omlx_inkling2_verify_sdpa_pass2",
        input_names=["partials", "sums", "maxs", "n_blocks"],
        output_names=["out"],
        source=_PASS2,
    )


@cache
def _arch_suffix() -> str:
    return str(mx.device_info().get("architecture", ""))[-1:]


def _two_pass(n_keys: int, gqa: int) -> bool:
    """MLX 0.32.4's route to ``sdpa_vector_2pass`` for one decode row."""
    devc = _arch_suffix()
    return (devc in ("d", "s") and n_keys >= 1024) or (gqa > 1 and n_keys >= 4096)


def _blocks(n_keys: int, gqa: int) -> int:
    """MLX 0.32.4's block count for a one-row (``n_simds == gqa``) call."""
    devc = _arch_suffix()
    n_simds = gqa
    if devc == "s":
        blocks = 64
        if n_keys > 1024 and n_simds > 4:
            if n_keys <= 8192:
                blocks = 128
            elif n_keys <= 32768:
                blocks = 256
            elif n_keys <= 65536:
                blocks = 512
            else:
                blocks = 1024
    elif devc == "d":
        blocks = 128
        if n_simds <= 2 and n_keys > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= n_keys < 65536:
                blocks = 512
            elif n_keys >= 65536:
                blocks = 1024
    else:
        blocks = 64 if n_simds >= 4 else 32
    env = int(os.environ.get("MLX_SDPA_BLOCKS", "0") or 0)
    if env > 0:
        blocks = ((env + 31) // 32) * 32
    return blocks


def rows_attention(q, k, v, rel, sink, *, scale: float, window: int):
    """Return [1, Hq, L, D] or None for blocks needing the serial path."""
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    if (
        mx.default_device() != mx.gpu
        or b != 1
        or not 1 < length <= MAX_ROWS
        or hq % hkv
        or d % 32
        or v.shape[-1] != d
        or q.dtype not in (mx.float16, mx.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or rel.dtype != q.dtype
    ):
        return None
    gqa = hq // hkv
    if (
        not _two_pass(s, gqa)
        and (hq, hkv, d) == (24, 8, 128)
        and q.dtype == mx.bfloat16
        and length <= s <= rel.shape[-1]
        and (not window or s <= window)
        and _short_supported()
    ):
        out = _short_kernel()(
            inputs=[q, k, v, rel, sink.astype(q.dtype), mx.array([scale], mx.float32)],
            template=[("T", q.dtype)],
            grid=(512 * hq, (length + 1) // 2, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(b, length, hq, d)],
            output_dtypes=[q.dtype],
        )[0]
        return out.transpose(0, 2, 1, 3)
    n_rows, lo_rows = [], []
    for r in range(length):
        sr = s - length + 1 + r
        lo = max(0, sr - window) if window else 0
        n_rows.append(sr - lo)
        lo_rows.append(lo)
    if not all(_two_pass(n, gqa) for n in n_rows):
        return None
    blocks = {_blocks(n, gqa) for n in n_rows}
    if len(blocks) != 1:
        return None
    blocks = blocks.pop()
    windowed = any(lo_rows)
    dt = q.dtype
    out_shapes = [
        (b * hq * length * blocks * d,),
        (b * hq * length * blocks,),
        (b * hq * length * blocks,),
    ]
    common = [
        ("T", dt),
        ("D", d),
        ("V", d),
        ("L", length),
        ("HQ", hq),
        ("GQA", gqa),
        ("R", int(rel.shape[-1])),
        ("BLOCKS", blocks),
    ]
    if not windowed:
        # Past ~16K keys two rows per simdgroup measured fastest (M1 Max).
        rps = min(length, SHARED_MAX_ROWS if s < 16384 else 2)
        groups = (length + rps - 1) // rps
        partials, sums, maxs = _pass1_shared()(
            inputs=[
                q,
                k,
                v,
                rel,
                sink.astype(dt),
                mx.array(n_rows, dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
            ],
            template=common + [("RPS", rps)],
            grid=(32 * hkv, gqa * b, groups * blocks),
            threadgroup=(32, gqa, 1),
            output_shapes=out_shapes,
            output_dtypes=[dt, mx.float32, mx.float32],
        )
    else:
        partials, sums, maxs = _pass1()(
            inputs=[
                q,
                k,
                v,
                rel,
                sink.astype(dt),
                mx.array(n_rows, dtype=mx.int32),
                mx.array(lo_rows, dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
            ],
            template=common + [("TK", _TK)],
            grid=(32 * hkv, gqa * b, length * blocks),
            threadgroup=(32, gqa, 1),
            output_shapes=out_shapes,
            output_dtypes=[dt, mx.float32, mx.float32],
        )
    out = _pass2()(
        inputs=[partials, sums, maxs, mx.array([blocks], dtype=mx.int32)],
        template=[("T", dt), ("D", d), ("L", length), ("HQ", hq)],
        grid=(1024 * b * hq, length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[dt],
    )[0]
    return out.transpose(0, 2, 1, 3)
