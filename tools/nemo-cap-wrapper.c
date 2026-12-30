/*
 * Tiny capability wrapper for RustingStrata's Vulkan priority extension.
 *
 * Install once with `cap_sys_nice,cap_setpcap=eip` (see
 * tools/install-nemo-cap-wrapper.sh). The wrapper moves CAP_SYS_NICE into its
 * inheritable set, raises it into the ambient set, and execs the requested
 * command. Ambient CAP_SYS_NICE then survives exec of a rebuilt
 * `target/release/rustingstrata` (which itself has no file capabilities), so no
 * per-build `sudo setcap` is needed.
 *
 * Usage: rustingstrata-cap /path/to/rustingstrata [args...]
 */
#include <errno.h>
#include <linux/capability.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

struct cap_hdr {
    uint32_t version;
    int pid;
};

struct cap_dat {
    uint32_t effective;
    uint32_t permitted;
    uint32_t inheritable;
};

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s COMMAND [ARGS...]\n", argv[0]);
        return 2;
    }

    /* File caps give us CAP_SETPCAP + CAP_SYS_NICE in P/E but not I, and the
     * ambient raise requires CAP_SYS_NICE in both P and I. Add it to I first. */
    struct cap_hdr hdr = { _LINUX_CAPABILITY_VERSION_3, 0 };
    struct cap_dat dat[2];
    memset(dat, 0, sizeof(dat));
    if (syscall(SYS_capget, &hdr, dat) != 0) {
        fprintf(stderr, "rustingstrata-cap: capget: %s\n", strerror(errno));
        return 126;
    }
    dat[0].inheritable |= (uint32_t)1u << CAP_SYS_NICE;
    if (syscall(SYS_capset, &hdr, dat) != 0) {
        fprintf(stderr, "rustingstrata-cap: capset: %s\n", strerror(errno));
        return 126;
    }
    if (prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_RAISE, CAP_SYS_NICE, 0, 0) != 0) {
        fprintf(stderr, "rustingstrata-cap: cannot raise CAP_SYS_NICE: %s\n", strerror(errno));
        fprintf(stderr, "rustingstrata-cap: reinstall with `cap_sys_nice,cap_setpcap=eip` (see tools/install-nemo-cap-wrapper.sh)\n");
        return 126;
    }

    execvp(argv[1], &argv[1]);
    fprintf(stderr, "rustingstrata-cap: exec %s: %s\n", argv[1], strerror(errno));
    return 127;
}
