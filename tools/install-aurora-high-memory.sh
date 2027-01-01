#!/usr/bin/bash
# Provision the rebuild service and install the locally verified Aurora 29 module.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin
k=7.4.0-aurora29
[[ $EUID == 0 && $(uname -r) == "$k" ]]
src=$(dirname "$(realpath "$0")")
base=/usr/local/libexec/aurora-high-memory
hook=/etc/kernel/install.d/99-aurora-high-memory.install
units=/etc/systemd/system
install -d -m 0755 "$base"
install -m 0755 "$src"/aurora/{compile,build,verify,rebuild,install} "$base/"
install -m 0644 "$src"/aurora/*.sha256 "$src/aurora-high-memory.patch" "$base/"
install -m 0755 "$1/bindgen" "$base/bindgen"
echo "e6bd207d72573220f67f4e5ca87dec94640bfd6dae2404abc05de7d405d7478a  $base/bindgen" | sha256sum -c -
install -m 0755 "$src/aurora/${hook##*/}" "$hook"
install -m 0644 "$src"/aurora/*.{service,timer} "$units/"
restorecon -R "$base" "$hook" "$units"/aurora-high-memory*
systemctl daemon-reload
systemd-analyze verify "$units"/aurora-high-memory*
systemctl enable aurora-high-memory-boot.service
systemd-run --quiet --collect --wait --pipe -p DynamicUser=yes -p PrivateTmp=yes \
    -p ProtectHome=yes "$base/bindgen" --version
if [[ ! -e /lib/modules/$k/updates/drm_aurora.ko ]]; then
    "$base/install" "$k" "$1/drm_aurora.ko" c86d16f1914be7e4e5eb064f081a8a6c25a527862bb3a82c01ae7cfd952b085f
fi
"$base/verify" "$k" "$(modinfo -k "$k" -n drm_aurora)"
systemctl start "aurora-high-memory@$k.service"
systemctl is-enabled aurora-high-memory-boot.service
grubby --default-kernel
