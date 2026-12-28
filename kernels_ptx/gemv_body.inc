// gemv_body.inc: one entry of mxfp4_decode_gemv.ptx. The includer defines
//   ENTRY   entry name
//   K       elements per weight row: 5120 (w1 | w3) or 2304 (w2)
//   URB     weight bytes per unit, USB scale bytes per unit, RPU rows per unit
//
// A unit is what one warp works on at a time: 5 blocks per lane. K = 5120 fills it with one row (160 blocks of 32).
// K = 2304 is 72 blocks a row, so a unit is two rows, 144 blocks: block 2 changes row at lane 8, and only lanes 0..15 have
// a block 4. Lane l always meets the same five x blocks, so x stays in registers.

#define ADD(y) fma.rn.f32 y, %f2, %f3, y;
#if RPU == 1
#define RUN_UNIT                                      \
  mov.f32 %y0, 0f00000000;                            \
  BLOCK(0, %all) ADD(%y0)                             \
  BLOCK(1, %all) ADD(%y0)                             \
  BLOCK(2, %all) ADD(%y0)                             \
  BLOCK(3, %all) ADD(%y0)                             \
  BLOCK(4, %all) ADD(%y0)                             \
  REDUCE(%y0)                                         \
  STORE(%y0, 0)                                       \
  add.u64 %yp, %yp, 8;
#else
#define RUN_UNIT                                      \
  mov.f32 %y0, 0f00000000;                            \
  mov.f32 %y1, 0f00000000;                            \
  BLOCK(0, %all) ADD(%y0)                             \
  BLOCK(1, %all) ADD(%y0)                             \
  BLOCK(2, %all) @%lo ADD(%y0) @!%lo ADD(%y1)         \
  BLOCK(3, %all) ADD(%y1)                             \
  BLOCK(4, %q4) ADD(%y1)                              \
  REDUCE(%y0)                                         \
  REDUCE(%y1)                                         \
  STORE(%y0, 0)                                       \
  STORE(%y1, 2)                                       \
  add.u64 %yp, %yp, 16;
#endif

.visible .entry ENTRY(
  .param .u64 p_items,   // u32 [n, 2]: {expert, x row}
  .param .u64 p_w,       // E2M1 [experts, rows, K / 2 bytes], even element in the low nibble
  .param .u64 p_wsf,     // UE8M0 [experts, rows, K / 32]
  .param .u64 p_x,       // E4M3 [x rows, K]
  .param .u64 p_xsf,     // UE8M0 [x rows, K / 32]
  .param .u64 p_y,       // out: bf16 [n, rows]
  .param .u32 p_rows,    // weight rows per expert, a multiple of RPU
  .param .u32 p_parts,   // CTAs per item; the grid is n * parts
  .param .u32 p_flags    // bit 0: items was complete before the grid this one depends on was launched, so weights may be
                         //        prefetched before griddepcontrol.wait
                         // bit 1: the grid that depends on this one sets bit 0
)
.reqntid 128, 1, 1
{
  .shared .align 16 .b8 xs[10240];   // [block, 16 pairs] f16x2, in the order DECODE produces weights
  .shared .align 16 .b8 ss[640];     // f32 [block], x scale * 2^7
  .shared .align 16 .b8 ring[RING];  // [warp, slot]: a unit's weights, then its scales
  .shared .align 8 .b64 full[BARRIERS];              // [warp, slot]: the slot's copies have landed

  .reg .b32 %x0_<16>, %x1_<16>, %x2_<16>, %x3_<16>, %x4_<16>;
  .reg .b32 %w0, %w1, %w2, %w3, %c, %t<8>, %r<32>, %a;
  .reg .b32 %ring, %bars, %off, %slot, %phase, %sl, %br, %wb, %sb;
  .reg .f32 %sx<5>, %y0, %y1, %f<8>;
  .reg .b16 %h<4>;
  .reg .b64 %d<24>, %wp, %sp, %yp, %pol;
  .reg .pred %early, %more, %q4, %lo, %l0, %all, %p<8>;

  createpolicy.fractional.L2::evict_first.b64 %pol, 1.0;
  mov.u32 %r0, %tid.x;
  and.b32 %r1, %r0, 31;          // lane
  shr.u32 %r2, %r0, 5;           // warp
  mov.u32 %r3, %ctaid.x;
  ld.param.u32 %r4, [p_parts];
  ld.param.u32 %r5, [p_rows];
  ld.param.u32 %r6, [p_flags];
  div.u32 %r7, %r3, %r4;         // item
  rem.u32 %r8, %r3, %r4;         // part
#if RPU == 2
  shr.u32 %r9, %r5, 1;
  setp.lt.u32 %q4, %r1, 16;
  setp.lt.u32 %lo, %r1, 8;
#else
  mov.b32 %r9, %r5;
  setp.lt.u32 %q4, %r1, 32;
#endif
  setp.eq.u32 %l0, %r1, 0;
  mul.lo.u32 %r10, %r8, %r9;
  div.u32 %r10, %r10, %r4;       // first unit of the part
  add.u32 %r11, %r8, 1;
  mul.lo.u32 %r11, %r11, %r9;
  div.u32 %r11, %r11, %r4;       // one past its last unit
  add.u32 %r12, %r10, %r2;       // this warp's first unit; it takes every fourth
  sub.s32 %r13, %r11, %r12;
  add.s32 %r13, %r13, 3;
  shr.s32 %r13, %r13, 2;         // units left for this warp, <= 0 for none

  and.b32 %t0, %r6, 1;
  setp.ne.b32 %early, %t0, 0;
  @!%early griddepcontrol.wait;

  ld.param.u64 %d0, [p_items];
  cvta.to.global.u64 %d0, %d0;
  mul.wide.u32 %d1, %r7, 8;
  add.u64 %d0, %d0, %d1;
  ld.global.nc.v2.u32 {%r14, %r15}, [%d0];   // expert, x row

  // weight and scale pointers of the first unit
  mad.lo.u32 %t1, %r14, %r9, %r12;
  ld.param.u64 %wp, [p_w];
  cvta.to.global.u64 %wp, %wp;
  mul.wide.u32 %d2, %t1, URB;
  add.u64 %wp, %wp, %d2;
  ld.param.u64 %sp, [p_wsf];
  cvta.to.global.u64 %sp, %sp;
  mul.wide.u32 %d4, %t1, USB;
  add.u64 %sp, %sp, %d4;
  ld.param.u64 %yp, [p_y];
  cvta.to.global.u64 %yp, %yp;
  mul.wide.u32 %d6, %r7, %r5;
  mul.wide.u32 %d7, %r12, RPU;
  add.u64 %d6, %d6, %d7;
  shl.b64 %d6, %d6, 1;
  add.u64 %yp, %yp, %d6;

  setp.eq.s32 %all, 0, 0;
  mov.u32 %ring, ring;
  mul.lo.u32 %t0, %r2, SLOTS * (URB + USB);
  add.u32 %ring, %ring, %t0;     // this warp's slots
  mov.u32 %bars, full;
  mul.lo.u32 %t0, %r2, SLOTS * 8;
  add.u32 %bars, %bars, %t0;     // and their barriers

  // The ring is requested before waiting on the previous kernel: weights do not depend on it.
  mov.b32 %slot, 0;
  mov.b32 %sl, %ring;
  mov.b32 %br, %bars;
fill:
  @%l0 mbarrier.init.shared::cta.b64 [%br], 1;
  setp.lt.s32 %p0, %slot, %r13;
  and.pred %p0, %p0, %l0;
  FILL(%p0)
  add.u32 %sl, %sl, URB + USB;
  add.u32 %br, %br, 8;
  add.u32 %slot, %slot, 1;
  setp.lt.u32 %p0, %slot, SLOTS;
  @%p0 bra.uni fill;

  griddepcontrol.wait;
  and.b32 %t0, %r6, 2;
  setp.ne.b32 %p2, %t0, 0;
  @%p2 fence.acq_rel.gpu;
  griddepcontrol.launch_dependents;

  // Stage x once per CTA: 8 elements per thread per turn.
  ld.param.u64 %d8, [p_x];
  cvta.to.global.u64 %d8, %d8;
  mul.wide.u32 %d9, %r15, K;
  add.u64 %d8, %d8, %d9;
  ld.param.u64 %d10, [p_xsf];
  cvta.to.global.u64 %d10, %d10;
  mul.wide.u32 %d11, %r15, K / 32;
  add.u64 %d10, %d10, %d11;
  mov.u32 %r16, xs;
  mov.u32 %r17, ss;
  mov.b32 %r18, %r0;
  mov.b32 %r19, 0x78007800;      // {2^15, 2^15} in f16
stage_x:
  mul.wide.u32 %d12, %r18, 8;
  add.u64 %d12, %d8, %d12;
  ld.global.nc.v2.b32 {%t0, %t1}, [%d12];
  X_PAIR(%r20, %t0, %t1, 0x7030)
  X_PAIR(%r21, %t0, %t1, 0x5010)
  X_PAIR(%r22, %t0, %t1, 0x6020)
  X_PAIR(%r23, %t0, %t1, 0x4000)
  shl.b32 %r24, %r18, 4;
  add.u32 %r24, %r16, %r24;
  st.shared.v4.b32 [%r24], {%r20, %r21, %r22, %r23};
  add.u32 %r18, %r18, 128;
  setp.lt.u32 %p3, %r18, K / 8;
  @%p3 bra stage_x;
  mov.b32 %r18, %r0;
stage_s:
  setp.lt.u32 %p3, %r18, K / 32;
  @!%p3 bra staged;
  cvt.u64.u32 %d13, %r18;
  add.u64 %d13, %d10, %d13;
  ld.global.nc.u8 %t0, [%d13];
  shl.b32 %t0, %t0, 23;
  mul.f32 %f0, %t0, 0f43000000;  // * 128
  shl.b32 %t1, %r18, 2;
  add.u32 %t1, %r17, %t1;
  st.shared.f32 [%t1], %f0;
  add.u32 %r18, %r18, 128;
  bra.uni stage_s;
staged:
  bar.sync 0;

  X_SLOT(0, %all)
  X_SLOT(1, %all)
  X_SLOT(2, %all)
  X_SLOT(3, %all)
#if RPU == 2
  // Lanes 16..31 have no block 4.
  mov.f32 %sx4, 0f00000000;
  ZERO4(%x4_)
  mov.b32 %x4_4, 0; mov.b32 %x4_5, 0; mov.b32 %x4_6, 0; mov.b32 %x4_7, 0;
  mov.b32 %x4_8, 0; mov.b32 %x4_9, 0; mov.b32 %x4_10, 0; mov.b32 %x4_11, 0;
  mov.b32 %x4_12, 0; mov.b32 %x4_13, 0; mov.b32 %x4_14, 0; mov.b32 %x4_15, 0;
#endif
  X_SLOT(4, %q4)

  setp.le.s32 %p3, %r13, 0;
  @%p3 bra.uni done;
  mov.b32 %slot, 0;
  mov.b32 %phase, 0;
row_loop:
  mul.lo.u32 %off, %slot, URB + USB;
  add.u32 %sl, %ring, %off;
  shl.b32 %br, %slot, 3;
  add.u32 %br, %bars, %br;
  shl.b32 %t0, %r1, 4;
  add.u32 %wb, %sl, %t0;         // this lane's weights
  add.u32 %sb, %sl, %r1;
  add.u32 %sb, %sb, URB;         // and scales
landed:
  mbarrier.try_wait.parity.shared::cta.b64 %p4, [%br], %phase;
  @!%p4 bra landed;
  RUN_UNIT
  setp.gt.s32 %more, %r13, SLOTS;
  and.pred %more, %more, %l0;
  FILL(%more)
  add.u32 %slot, %slot, 1;
  setp.eq.u32 %p4, %slot, SLOTS;
  @%p4 mov.b32 %slot, 0;
  @%p4 xor.b32 %phase, %phase, 1;
  sub.s32 %r13, %r13, 1;
  setp.gt.s32 %p4, %r13, 0;
  @%p4 bra.uni row_loop;
done:
  ret;
}
