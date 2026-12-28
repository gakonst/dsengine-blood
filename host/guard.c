/* Calls the hot-reloaded tick so that a Blood trap inside it returns here instead
 * of ending the process, which would throw away the weights in HBM.
 *
 * An --export-rt host longjmps to __blood_export_jmp when a trap finds it set, and
 * exits when it is NULL. Blood 0.0.26 arms it only for cdylib exports, so the host
 * arms it here. The symbol is looked up at run time because test binaries do not
 * export it; they call straight through. A segfault or a CUDA abort is not a Blood
 * trap and still ends the process. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>

#define DS_TICK_TRAPPED (-100)

typedef int32_t (*tick_fn)(uint32_t op, uint64_t state, uint64_t now_ns);

int32_t ds_guarded_tick(uint64_t fp, uint32_t op, uint64_t state, uint64_t now_ns) {
  tick_fn tick = (tick_fn)(uintptr_t)fp;
  void *volatile *slot = (void *volatile *)dlsym(RTLD_DEFAULT, "__blood_export_jmp");
  if (!slot) return tick(op, state, now_ns);

  jmp_buf here;
  void *volatile outer = *slot;
  if (_setjmp(here)) {
    *slot = outer;
    const char *why = (const char *)dlsym(RTLD_DEFAULT, "__blood_export_err");
    fprintf(stderr, "dshost: tick trapped: %s\n", why ? why : "(no message)");
    return DS_TICK_TRAPPED;
  }
  *slot = &here;
  int32_t rc = tick(op, state, now_ns);
  *slot = outer;
  return rc;
}
