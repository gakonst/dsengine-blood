/* kx_io.h: tensors and plugin kinds the fused kernels add to the ABI. Values continue ../kernels/include/ds_kernel_io.h.
 * T = plan->num_tokens, H = hidden_size, E = 384 experts, k = 6. All pointers are device pointers. */
#ifndef KX_IO_H
#define KX_IO_H

/* DsKernelKind values for plugins with no slot in abi/ds_kernel_plugin.h yet. The MoE and attention plugins use the
 * existing DS_KERNEL_MXFP4_MOE and DS_KERNEL_CSA_PREFILL and are drop-in replacements. */
enum { KX_KERNEL_MHC_NORM_QUANT = 0x10, KX_KERNEL_ROUTER_PERMUTE = 0x11, KX_KERNEL_DENSE_FP8 = 0x12 };

typedef enum KxIoKind {
  /* fused_mhc_norm_quant: one half-layer step. With a sublayer output it also folds in the previous sublayer's
   * hc_post. The routing of coefficients follows the model: hc_mixes(x) is computed on the stream entering a
   * sublayer, its post and comb are applied after that sublayer, its pre collapses the stream for the next one. */
  KX_IO_HC_STREAM = 0x200,   /* in: bf16 [T, 4, H], the residual stream */
  KX_IO_HC_SUBLAYER = 0x201, /* in: bf16 [T, H], output of the previous sublayer; absent = no hc_post */
  KX_IO_HC_COEF_IN = 0x202,  /* in: f32 [T, 24] = pre[4], post[4], comb[4][4] of the previous step */
  KX_IO_HC_STREAM_OUT = 0x203, /* out: bf16 [T, 4, H]; may alias HC_STREAM; needed with HC_SUBLAYER */
  KX_IO_HC_COEF_OUT = 0x204, /* out: f32 [T, 24] */
  KX_IO_HC_X8 = 0x205,       /* out: E4M3 [T, H], normed and quantized sublayer input */
  KX_IO_HC_X8_SCALE = 0x206, /* out: UE8M0 [T, H / 32] */
  KX_IO_HC_X16 = 0x207,      /* out, optional: bf16 [T, H], the normed input before quantization */
  KX_IO_HC_IS_FFN = 0x208,   /* marker (pointer ignored): use the ffn norm and hc_ffn_* weights, not the attention ones */

  /* fused_router_permute */
  KX_IO_ROUTE_X = 0x210,       /* in: bf16 [T, H] */
  KX_IO_ROUTE_RANK = 0x211,    /* out: i32 [T, k], rank of (t, j) among its expert's rows inside its 128-token block */
  KX_IO_ROUTE_BLOCK_OFF = 0x212, /* out: i32 [ceil(T / 128), E], first row of each expert's share of each block */
  KX_IO_ROUTE_EXPERT_OFF = 0x213, /* out: i32 [E + 1], first row of each expert */
  KX_IO_ROUTE_LIST = 0x214,    /* out, optional: i32 [T * k], row -> t * 8 + j, sorted by (expert, t) */

  /* fused_mxfp4_moe_cutlass: the three ROUTE_* tables above skip its own counting pass; HC_X8 / HC_X8_SCALE as an
   * input skip its activation quantization. */

  /* dense FP8: one GEMM per launch, selected by which input is bound */
  KX_IO_DENSE_X8 = 0x220,       /* in: E4M3 [T, K] */
  KX_IO_DENSE_X8_SCALE = 0x221, /* in: UE8M0 [T, K / 32] */
  KX_IO_DENSE_W = 0x222,        /* in: E4M3 [M, K] */
  KX_IO_DENSE_W_SCALE = 0x223,  /* in: UE8M0 [ceil(M / 32), K / 32] */
  KX_IO_DENSE_Y = 0x224,        /* out: bf16 [T, M] */
  KX_IO_DENSE_GROUPS = 0x225    /* optional: byte_size = groups G; x8 is [G, T, K], w [G * M, K], y [G, T, M] */
} KxIoKind;

#endif
