#!/usr/bin/env python3
"""Adds ds_engine_seq_truncate to engine_cu: copies truncate_patch.cu there and hooks it in with a few one-line edits.

    kv_cache/apply.py [--check] [ENGINE_DIR]     default ../engine_cu

Every edit names a line that must occur exactly once, so on a source that has moved on it changes nothing and says
which line is gone. Running it again only refreshes truncate.cu. --check writes nothing.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RUN = "void run(ds::Batch& b, int* best, float* logits);"
EDITS = [
    ("engine.h", "  float* comp_state[4] = {};\n", "  float* comp_state[4] = {};\n  bf16* ckpt = nullptr;  // window copies: [seq][slot][layer][WIN][HD], see truncate.cu\n"),
    ("engine.h", f"  {RUN}\n", f"  {RUN}\n" + """  void run_batch(ds::Batch& b, int* best, float* logits);

  // truncate.cu
  struct Kept {
    int lo = 0;    // window positions from lo on are still in the ring
    int mark = 0;  // where the copy in slot 0 ends, 0 if there is none
  };
  std::vector<Kept> kept;
  int truncate(int seq, int n);
  int ckpt_slots() const;
  void alloc_ckpt(ds::Rank& R);
"""),
    ("forward.cu", "void ds_engine::run(Batch& b, int* best, float* logits) {", "void ds_engine::run_batch(Batch& b, int* best, float* logits) {"),
    ("forward.cu", "{ alloc_buffers(R); }", "{ alloc_buffers(R), alloc_ckpt(R); }"),
    ("ds_engine.h", "DS_ENGINE_API int32_t ds_engine_seq_reset(ds_engine *engine, int32_t seq);\n", """DS_ENGINE_API int32_t ds_engine_seq_reset(ds_engine *engine, int32_t seq);
/* Cuts seq back to at most new_len tokens, so that a prompt with the same start can go on from there.
 * Returns the length kept, or a negative code. It can be less than new_len, even 0: an engine may only be
 * able to go back to some positions. The caller appends whatever is missing. A new_len beyond the end
 * changes nothing. Libraries from before this call lack the symbol, so look it up as optional. */
DS_ENGINE_API int32_t ds_engine_seq_truncate(ds_engine *engine, int32_t seq, int32_t new_len);
"""),
    ("Makefile", " forward)", " truncate forward)"),
]

# If a reset clears more than this, the engine keeps state per sequence that truncate.cu does not know about.
RESET = """  e->hist[seq].clear();
  return DS_ENGINE_OK;
"""


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    engine = pathlib.Path(args[0] if args else HERE.parent / "engine_cu").resolve()
    files = {name: (engine / name).read_text() for name, _, _ in EDITS}
    new, missing, done = dict(files), [], 0
    for name, old, text in EDITS:
        if text in files[name]:
            done += 1
        elif new[name].count(old) == 1:
            new[name] = new[name].replace(old, text)
        else:
            missing.append(f"{name}: expected once, found {new[name].count(old)} times: {old.strip()}")
    if RESET not in files["forward.cu"]:
        missing.append("forward.cu: ds_engine_seq_reset clears more than hist. ds_engine::truncate must drop that state too: add it there, then change RESET here")
    if missing:
        sys.exit("nothing was changed\n" + "\n".join(missing))
    if "--check" in sys.argv:
        print(f"{engine}: {len(EDITS) - done} edits to make, {done} already there")
        return
    for name, text in new.items():
        if text != files[name]:
            (engine / name).write_text(text)
    (engine / "truncate.cu").write_text((HERE / "truncate_patch.cu").read_text().replace(
        "// kv_cache/apply.py copies this file to engine_cu/truncate.cu and hooks it in. The reasoning\n// is in truncate_and_swa_spec.md; in short,",
        "// The reasoning is in ../kv_cache/truncate_and_swa_spec.md; in short,"))
    print(f"{engine}: {len(EDITS) - done} edits made, {done} were there, truncate.cu written")


main()
