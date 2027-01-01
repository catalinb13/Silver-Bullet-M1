# T6001 (M1 Max) PMP AGX Bandwidth Vote (`agx_vote_hold`)

On Apple M1 Max (`T6001` / `G13C`), `drm_aurora` does not yet call
`apple_pmp_agx_activity_begin()` / `apple_pmp_agx_activity_end()` (declared in
`<linux/soc/apple/pmp-report.h>`). Without the PMP AGX PS-REQ bit 9 vote,
memory/SLC/fabric bandwidth drops drastically:

| Benchmark | Without `agx_vote_hold` (`aurora29`) | With `agx_vote_hold` (`aurora27`) | Delta |
| --- | ---: | ---: | ---: |
| 32 MiB `mt=2` `READ4x` (SLC) | 355.8 GB/s | **616.0 GB/s** | **+73.1%** |
| 32 MiB `mt=0` `READ4x` (SLC) | 352.7 GB/s | **592.2 GB/s** | **+67.9%** |
| 256 MiB `mt=0` `READ4x` (DRAM) | 246.7 GB/s | **368.3 GB/s** | **+49.3%** |
| 256 MiB `mt=0` `XOR4x` (DRAM) | 235.7 GB/s | **365.4 GB/s** | **+55.0%** |
| 256 MiB `Q0 EXCLUSIVE` copy | 223.6 GB/s | **331.2 GB/s** | **+48.1%** |
| NemoChonk `m1-prose` pooled | 33.18 tok/s | **40.92 tok/s** | **+23.3%** |

## Build & install for a new kernel (e.g. `7.4.0-aurora29`)

```bash
make -C tools/agx-vote-hold KVER=7.4.0-aurora29 LLVM=1
sudo install -D -m 0644 tools/agx-vote-hold/agx_vote_hold.ko \
  /lib/modules/7.4.0-aurora29/extra/agx_vote_hold.ko
sudo depmod -a 7.4.0-aurora29
echo agx_vote_hold | sudo tee /etc/modules-load.d/agx_vote_hold.conf
```

## Proper upstream fix

Wire `apple_pmp_agx_activity_begin()` / `apple_pmp_agx_activity_end()` (and
`apple_pmp_agx_activity_release()` on driver unbind) into `drm_aurora`'s Tier-3
T6001 submit/completion path so the PMP vote rises dynamically under GPU load
and drops after `agx_vote_idle_ms` when idle.
