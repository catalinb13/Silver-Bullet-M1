# Aurora high-memory driver

On this M1 Max the expected per-client limit is 64,631,985,408 bytes
(60.19 GiB). The live Vulkan budget can be smaller. Check after reboot with

```bash
uname -r
cat /sys/class/drm/card0/device/gpu_memory
vulkaninfo 2>/dev/null | grep -E 'size   =|budget ='
```

The patch changes the private GEM system reserve from 1/8 to 1/32 of RAM
and the other-client reserve from 1/16 to 1/64 of the fixed client allowance.
Fixed pin limits stay unchanged. All clients share the increased risk of
desktop stalls or out-of-memory failures. The module is unsigned.

## Automatic builds

The kernel-install hook queues a systemd timer 90 seconds after an Aurora
kernel is added. A boot service catches missed builds for the running
release. Allow several minutes before rebooting after an update. A driver
installed after startup takes effect at the next boot.

```bash
k=$(uname -r)  # substitute the new release when checking before reboot
systemctl status "aurora-high-memory@$k.timer" "aurora-high-memory@$k.service"
journalctl -u "aurora-high-memory@$k.service"
modinfo -k "$k" -n drm_aurora
```

Look for the module under `updates/`. The on-disk path does not confirm
which driver is in memory. An existing override prevents duplicate builds.
The service retries failures at 15-minute intervals up to three attempts.
After fixing a failed prerequisite, retry with
`sudo systemctl restart "aurora-high-memory@$k.service"`.

The installer keeps the packaged driver intact. Rebuilds require a matching
kernel-aurora-devel package, a source revision in the Aurora RPM changelog,
Rust 1.97.1, the pinned Aurora bindgen 0.73.2 fixes, a compatible kernel
source layout, and another stock kernel boot entry. Keep Aurora 26 available
for recovery. Releases before Aurora 29 are excluded from automatic builds.
The build fetches pinned Linux sources from GitHub and checksum-verified
Rust components from static.rust-lang.org in a temporary dynamic-user
service. Kbuild uses two jobs. The installer checks the module's release,
parameter and imported symbols and checks the new initramfs before replacing
the old image. Review compiler or source changes before updating the pins.

## Recovery

For stock reserves append `drm_aurora.high_memory=0` to the kernel command
line in the boot menu. If the driver fails to load, boot Aurora 26.
To stop future builds disable the boot service and remove the hook.
Stop any pending timer and service for the affected release first.

```bash
sudo systemctl disable aurora-high-memory-boot.service
sudo unlink /etc/kernel/install.d/99-aurora-high-memory.install
```

To revert one release after stopping automation, set `k` to that release,
verify the packaged module is present, and run

```bash
sudo unlink "/lib/modules/$k/updates/drm_aurora.ko"
sudo depmod -a "$k"
sudo dracut --force --kver "$k"
```

Reboot to load the packaged driver. Avoid unloading the active display driver.
