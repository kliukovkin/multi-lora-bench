"""Write benchmarks/bench_textgen_lora_skip.py: the artifact's benchmark with one change to lora_vllm_backbone.
The original admits the next request in arrival order only if its adapter id equals that of the running set.
The variant admits the earliest waiting request whose adapter id equals that of the running set (skip-ahead),
so a batch still holds one adapter id at a time, but a waiting request with another id no longer blocks the queue."""
import sys
src = open("benchmarks/bench_textgen_lora.py").read()
i = src.index("def lora_vllm_backbone(")
j = src.index("\ndef ", i + 10)
seg = src[i:j]
def rep(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)
seg = rep(seg, "    next_req_idx = 0\n", "    next_req_idx = 0\n    pending = list(range(len(rs)))\n")
seg = rep(seg, "and next_req_idx < len(rs):", "and pending:")
seg = rep(seg, "                li = rs.lora_idx[next_req_idx]\n                can_add = workset_li == li\n",
          "                cand = next((i for i in pending if rs.lora_idx[i] == workset_li), None)\n                can_add = cand is not None\n")
seg = rep(seg, "            else:\n                can_add = True\n", "            else:\n                cand = pending[0]\n                can_add = True\n")
seg = rep(seg, "                idx = next_req_idx\n                next_req_idx += 1\n", "                idx = cand\n                pending.remove(cand)\n")
open("benchmarks/bench_textgen_lora_skip.py", "w").write(src[:i] + seg + src[j:])
print("SKIP_PATCH_OK")
