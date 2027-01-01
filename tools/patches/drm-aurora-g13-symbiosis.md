# drm_aurora / G13 (M1 Max) Hardware-Software Symbiosis Findings

Inspected directly against `aurora-silicon/linux` HEAD (`drivers/gpu/drm/aurora/`) on 2027-01-01.

## 1. Dual-Ledger Memory Caps (`gem.rs:583-585`)

```rust
writeln!(w, "limit {device}")?;
writeln!(w, "client_limit {client}")?;
writeln!(w, "held_limit {}", self.client_limit)?;
writeln!(w, "unreclaimable_limit {}", self.device_limit)?;
writeln!(w, "client_unreclaimable_limit {}", self.client_limit)?;
```

- **Impact on M1 Max (62.64 GiB RAM, `high_memory=1`):**
  - `limit` = 60.68 GiB, `client_limit` = 60.19 GiB.
  - `private_held` (normal Vulkan `type 0/1/2` allocations) increments `private_held` (`held_limit` prints `ram / 2` = 31.32 GiB, though live `aurora29` runs reached **42.68 GiB** `private_held` without refusal — `client_limit` is the binding aggregate cap).
  - `user_unreclaimable` (`VK_EXT_external_memory_host` imports) is capped independently at `client_unreclaimable_limit` = **31.32 GiB** (`ram / 2`).
- **Already improved upstream since `aurora29`:**
  - `gem.rs:380-390`: `swap_credit()` now subtracts `user_pinned` (`GEM_USERPTR` pages that stay on anon LRUs despite being pinned!) from `evictable_anon`.
  - `gem.rs:514-556`: `commit_pct` adds runtime percentage caps for `limit` / `client_limit` without rebooting or rebuilding the module.
- **Optimization opportunity (safe experiment):**
  - Expose optional `held_limit` / `client_unreclaimable_limit` module parameters (defaulting to stock `ram / 2`) only after validating desktop responsiveness, OOM behavior, and PSI under pressure.
  - Never raise limits without preserving `reserve()` (`RAM / 32`) and `swap_physical_floor()`.

## 2. Missing G13 `agx_stats` Telemetry (`fw/boot.rs:340`, `fw/telemetry.rs:365-380`)

In `fw/boot.rs:340`:

```rust
let agx_stats_init = KBox::new(
    AgxStats::new(
        !spec.is_tier3(),
        ...
    ),
    GFP_KERNEL,
)?;
```

In `chip.rs:2869-2884`, all G13 and G14 chips (M1/M1 Pro/M1 Max/M1 Ultra/M2/M2 Pro/M2 Max/M2 Ultra) use `tier3_39(...)`, so `spec.is_tier3()` is `true` and **all** `agx_stats` fields report `unsupported` on M1 Max.

- **Why this matters:** Without live `achieved_frequency_hz`, `pstate`, `util_device_percent`, and `power_mw` on G13, we cannot separate DRAM controller/clock throttling from AGX cache/shader policy when investigating the **233–260 GB/s DRAM vs 351 GB/s SLC vs ~350–370 GB/s Metal** gap.
- **Upstream target:** Wire Tier-3 G13/G14 firmware power/utilization counters into `AgxStats` (separate from Tier-1/2 classic and M3+ SKSM).
- **Upstream status:** Tracked by open PR `aurora-silicon/linux#8905` (*drm/aurora: report GPU load, clock and power on M1 and M2*).

## 3. Completion Workqueue & Doorbell Latency

Aurora's `/usr/share/doc/aurora-gamemode/GAMEMODE.md` already documents that pinning the userspace submit thread to P-cores cuts 2-in-flight latency by 9–11% (and our M1 Max probe measured **79.1 µs P-core vs 112.6 µs E-core vs 90.8 µs default, p90 118.2 vs 177.1 µs**). The remaining ~56–60 µs 16-in-flight floor includes:
- kernel submit ioctl + RTKit doorbell,
- `tier3_event_work_cb` (`fw.rs:397`) completion workqueue scheduling on E-cores under EAS.

- **Experiment:** Measure pinning/uclamp-boosting the `drm_aurora` mailbox IRQ (`406408000.mbox`) and `tier3_event_work_cb` workqueue (`WQ_HIGHPRI` / `uclamp.min`) to P-cores on G13 for both 1-in-flight LLM decode and 2-in-flight gaming frames, tracking total package watts per frame/token.

## 4. Linux MM: Missing MGLRU

`/sys/kernel/mm/lru_gen/` is absent on `7.4.0-aurora29`. Enabling `CONFIG_LRU_GEN=y` + `CONFIG_LRU_GEN_ENABLED=y` (matching SteamOS) should be evaluated in the next Aurora kernel build to prevent page-reclaim thrashing when desktop apps compete with large unified-memory GPU working sets.
- **Upstream status:** Tracked by open PR `aurora-silicon/linux#8753` (*arm64: configs: aurora-dist: enable MGLRU*).

## 5. Missing T6001 PMP AGX Bandwidth Vote Hook (**+49% to +73% Bandwidth!**)

`pmp_report.agx_vote=Y` (`agx_vote_idle_ms=250`) is enabled, and the kernel
exports `apple_pmp_agx_activity_begin()`, `apple_pmp_agx_activity_end()`,
`apple_pmp_agx_activity_release()`, and `apple_pmp_agx_activity_resume()` in
`<linux/soc/apple/pmp-report.h>`. However, `drivers/gpu/drm/aurora/` has **zero
callers**. Without asserting T6001 AGX PS-REQ bit 9, M1 Max drops from
**368.3 → 246.7 GB/s DRAM (-33.0%)**, **616.0 → 355.8 GB/s SLC (-42.2%)**, and
**40.92 → 33.18 tok/s NemoChonk decode (-18.9%)**.

- **Upstream fix:** Call `apple_pmp_agx_activity_begin()` / `end()` around
  in-flight Tier-3 T6001 GPU operations (and `release()` on unbind) so bandwidth
  scales dynamically with GPU activity and drops after `agx_vote_idle_ms`.
- **Temporary workaround:** `tools/agx-vote-hold/` rebuilds `agx_vote_hold.ko`
  for each new Aurora kernel release until `drm_aurora` wires the hook directly.
- **Upstream status:** Open PR `aurora-silicon/linux#9080` (*drm/aurora: report GPU activity to the PMP AGX vote*, `MERGEABLE`, review passed).

