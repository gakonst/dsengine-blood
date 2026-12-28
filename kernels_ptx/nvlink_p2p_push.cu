// nvlink_p2p_push.cu: a ring between two GPUs that needs no host after launch.
//
//   p2p_push       copies a message into the next slot of a ring in the peer's memory, then publishes it
//   p2p_pop        waits for the message, copies it out, then returns the slot
//   p2p_pingpong   round trips of one flag, timed on the device
//
// The producer GPU maps the consumer's memory with cuCtxEnablePeerAccess and writes it directly over NVLink: 128-bit
// stores for the payload, one st.release.sys for the flag. Every flag is polled by its owner in local memory and written
// by the other side, so nobody ever reads across the link:
//   Consumer memory: slots, and `ready` = messages published so far (written by the producer)
//   Producer memory: `freed` = messages the consumer is done with (written by the consumer)
//
// Ordering: a CTA's threads meet at a barrier, then one thread adds to a counter with acq_rel.sys, which makes the
// CTA's remote stores visible system-wide first. The CTA that brings the counter to gridDim.x has therefore observed all
// payload stores, and its st.release.sys publishes them. The other GPU's ld.acquire.sys pairs with it.
//
// One launch moves one message. Messages must be launched in order on each side (one stream does that). Below launch
// latency, call push() from the kernel that computed the data instead of launching p2p_push after it.
#include <cuda.h>
#include <cstdint>

typedef uint32_t u32;
typedef uint64_t u64;
#define DEV static __device__ __forceinline__

// All addresses are valid on the GPU that runs the kernel. Alignment: 16 bytes for data, 8 for flags; keep the two flags
// and the counters in different 128-byte lines.
struct Ring {
  char* slots;       // consumer memory
  u64* ready;        // consumer memory
  u64* freed;        // producer memory
  u32* cta_count;    // memory of the GPU running this kernel, zero before the first launch; one per side
  u32* error;        // the same; set to 1 when a wait times out
  u64 slot_bytes, num_slots;
  u64 timeout_ns;    // 0 = wait forever
};

DEV u64 ld_acquire_sys(const u64* p) {
  u64 v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_release_sys(u64* p, u64 v) { asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV u32 add_acq_rel_sys(u32* p, u32 v) {
  u32 r;
  asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEV u64 now_ns() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// Copies 16-byte words striped over the grid's threads. The source is read once, so it stays out of L1.
DEV void copy128(char* dst, const char* src, u64 bytes) {
  const u64 stride = u64(gridDim.x) * blockDim.x * 16;
  for (u64 at = (u64(blockIdx.x) * blockDim.x + threadIdx.x) * 16; at < bytes; at += stride)
    asm volatile(
        "{\n\t.reg .b32 a, b, c, d;\n\t"
        "ld.global.L1::no_allocate.v4.b32 {a, b, c, d}, [%1];\n\t"
        "st.global.L1::no_allocate.v4.b32 [%0], {a, b, c, d};\n\t}"
        ::"l"(dst + at), "l"(src + at) : "memory");
}

// True once *p >= want. One thread polls for the block.
DEV bool wait_for(const u64* p, u64 want, const Ring& r) {
  __shared__ u32 ok;
  if (threadIdx.x == 0) {
    const u64 t0 = now_ns();
    ok = 1;
    while (ld_acquire_sys(p) < want) {
      if (r.timeout_ns && now_ns() - t0 > r.timeout_ns) { ok = 0; *r.error = 1; break; }
      asm volatile("nanosleep.u32 32;");
    }
  }
  __syncthreads();
  return ok;
}

// Publishes flag = value after every CTA's writes. Whole block, after its last write.
DEV void publish(u32* count, u64* flag, u64 value, bool ok) {
  __syncthreads();
  if (threadIdx.x) return;
  // A CTA that timed out adds a large number, so a failed message is never published; the host resets the counter.
  if (add_acq_rel_sys(count, ok ? 1u : 0x10000u) + 1 != gridDim.x || !ok) return;
  *count = 0;
  st_release_sys(flag, value);
}

// seq counts messages from 0.
DEV void push(const Ring& r, const char* src, u64 bytes, u64 seq) {
  const bool ok = seq < r.num_slots || wait_for(r.freed, seq - r.num_slots + 1, r);
  if (ok) copy128(r.slots + seq % r.num_slots * r.slot_bytes, src, bytes);
  publish(r.cta_count, r.ready, seq + 1, ok);
}
DEV void pop(const Ring& r, char* dst, u64 bytes, u64 seq) {
  const bool ok = wait_for(r.ready, seq + 1, r);
  if (ok) copy128(dst, r.slots + seq % r.num_slots * r.slot_bytes, bytes);
  publish(r.cta_count, r.freed, seq + 1, ok);
}

// bytes must be a multiple of 16 and fit a slot.
extern "C" __global__ void __launch_bounds__(256) p2p_push(const __grid_constant__ Ring r, const char* src, u64 bytes, u64 seq) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  push(r, src, bytes, seq);
}
extern "C" __global__ void __launch_bounds__(256) p2p_pop(const __grid_constant__ Ring r, char* dst, u64 bytes, u64 seq) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  pop(r, dst, bytes, seq);
}

// Run on both GPUs at once with one thread. mine is polled locally, peer lives on the other GPU; both start at 0.
// first = 1 on the side that serves. out_ns gets the time of all round trips; one way is out_ns / (2 * rounds).
extern "C" __global__ void p2p_pingpong(u64* mine, u64* peer, u64 rounds, u32 first, u64* out_ns, u64 timeout_ns) {
  const u64 t0 = now_ns();
  for (u64 i = 1; i <= rounds; ++i) {
    if (first) st_release_sys(peer, i);
    while (ld_acquire_sys(mine) < i)
      if (timeout_ns && now_ns() - t0 > timeout_ns) { *out_ns = 0; return; }
    if (!first) st_release_sys(peer, i);
  }
  *out_ns = now_ns() - t0;
}
