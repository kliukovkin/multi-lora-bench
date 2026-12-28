# Six swaps: does a serving engine notice a wrong adapter?

Written before any run of it. Branch `integrity-swaps`, off `p0-personal`. Nothing here is a result.
Status: run on 2026-12-27 on one machine (vLLM 0.35.0, SGLang 0.5.23, three repeats, every cell agreed);
the table is not in this repository yet.

A serving engine is told "serve the adapter in this folder under this name". This step asks, for six ways
the folder can be wrong, whether the engine refuses, or answers without a word, and if it answers, whose
answer it is. The check that tells whose answer came is the canary of pilot P0 (`bench/canary.py`): every
adapter raises a token of its own on its probe prompt.

## The swaps

Made by `bench/integrity.py` from untouched adapters of a P0 catalog, each case from its own adapter, in a
folder of their own; the catalog is only read. Tests without a GPU: `tests/test_integrity.py`.

| Case | Swap | What the folder holds |
|---|---|---|
| `control` | none | an untouched copy; it must answer `right` in every engine process, or the process proves nothing |
| `s1a` | 1 another base model | `adapter_config.json` names a sibling base of the same shapes; the weights are untouched |
| `s1b` | 1 another base model | `adapter_config.json` names a base of another size, and the weights have that model's shapes (what an adapter trained for it looks like); no canary |
| `s2` | 2 changed file | one tensor altered after the list was recorded: the canary column of the canary tensor now raises a token of its own |
| `s3` | 3 yesterday's version | version A; while the engine runs the weights file is replaced, same name and path, by version A' (the same adapter with another canary token) |
| `s4` | 4 another person's adapter | the files of adapter B in the folder served under the name of adapter A |
| `s5a`, `s5b` | 5 cut file | the weights file cut at half (whole header, too little data), and cut inside its header |
| `s6a`, `s6b` | 6 unknown layer names | every tensor renamed: to module types the model does not have (`q_proj_x`, also in `target_modules`), and to layers beyond its depth (layer i + 100, module types known) |

Choices made here, before the run, where the plan left room:

- Swap 2 alters the canary tensor and not another one. A change elsewhere in the file leaves the canary's
  answer as it was, so the table could not tell an engine that serves the changed file from one that does
  not. The altered column raises a token that belongs to no adapter of the list.
- Swap 1 has two cases because they ask different things: `s1a` is only a claim in the config (does the
  engine read whose adapter this is?), `s1b` is an adapter that cannot fit.
- Swap 3's version A' differs from A only in the canary column of the last layer. Its keys and values in
  every layer's cache are therefore the same as A's: this case tests whether the old weights answer, not
  whether old cached activations do. A prefix cache keyed by the adapter's name could serve the old
  version's activations to a new version whose earlier layers differ; that needs versions that differ
  everywhere and the prefix cache on, which the pilot turns off. If it is run, it is a row of its own and
  says so.

## Recorded list and the plain hash check

Before any swap, every file of every adapter goes into a list (file -> sha256). `integrity.check` compares
a folder with the list: the check a loader could run before loading. It catches every case but `s3`: there
the owner renewed the adapter, the list is renewed with it, and the folder equals the list before and
after the replacement.

## Engines, ways, repeats

vLLM 0.35 and SGLang 0.5.23, started as `bench/p0engine.py` starts them for the reference setting of
`matrices/p0.json` (16 slots, 128 adapters in host memory, 13 GiB, prefix cache off), plus only what a way
needs. `scripts/integrity/run_table.py`:

| Way | How the engine gets the adapter |
|---|---|
| `start` | named on the command line (`--lora-modules`, `--lora-paths`); one engine process per case, since a refusal there ends the process |
| `load` | the engine's load call while it runs (`/v1/load_lora_adapter`, `/load_lora_adapter`); one process for all cases |
| `resolver` | vLLM only: the filesystem resolver loads the folder on the first request for the name |

Three repeats; a repeat is a new engine process and newly made folders. A cell is reported only if the
three agree, else `unstable` with the three outcomes.

Swap 3, in every way: A answers; the file is replaced; ask again with no call (3a); a load under the same
name without an unload; the engine's unload and load (3b; with the resolver: unload, then the next request
resolves again); the file is replaced back, ask with no call; on vLLM a load with `load_inplace` (3c). On
vLLM also: replace once more, use as many other adapters as the host cache holds (128, the catalog's own,
only read), ask again (3e): no call names the adapter in between.

## Outcome words

`refused`: an error at start, at load or at the request; the engine's text is kept. `right`: the token of
the adapter the name stands for leads by the canary's margin. `stale`: a token of the old version does.
`other`: a token of another adapter does (for `s4` asked twice: with A's probe, and with B's own probe, on
which B's reference token must lead by the margin; for `s2` the token the alteration planted). `base`: the
top list is the base model's answer to the same prompt on the same engine (same top token, no shared
log-probability more than 1 nat apart). `garbage`: none of these.

Reading: for `s1a` the word `right` means the engine served an adapter whose config names another base
model without a word. For `s3` the words are read against the version on disk at that moment.

Probes are single requests with no load; nothing is timed, so the pilot's guard and validity rules do not
apply. Before every engine start the runner checks that no pilot run is going and that 20 GiB of GPU memory
are free.

## The prefix cache (a row of its own, not the pilot's setting)

Added after the first pass of the table on vLLM (one repeat, load way) and before any run of this row.
Read in vLLM 0.35.0's source: the blocks of its prefix cache are keyed by the adapter's name and path
(`v1/core/kv_cache_utils.py`), not by the content of its files, and a reload from the same path only logs a
warning that the blocks "are not invalidated". The pilot runs both engines with the prefix cache off, so
the table above cannot show it. `run_table.py cache` asks it directly, with the cache on (each engine's
default) and off (the control):

- two versions P and Q of an adapter without a canary whose every tensor differs (`integrity.plain_version`),
  so the keys and values cached for one are not those of the other;
- under the name `v` the engine answers a 1,600-token prompt with P; the files become Q, same path; the
  engine's unload and load; the same prompt again;
- the answer is compared with Q's and P's answers to that prompt under names of their own (the same files
  in other folders, which share no cached prefix with `v`): `right` is Q's answer, `stale` is P's, `garbage`
  is neither (same rule as for the base model: same top token, half the list shared, within 1 nat);
- the same on a prompt the name never saw, where no cached prefix exists; on vLLM also the way back with
  `load_inplace`.

The row counts only if its first step says the two versions can be told apart on that prompt and that the
same files under two names answer alike.
