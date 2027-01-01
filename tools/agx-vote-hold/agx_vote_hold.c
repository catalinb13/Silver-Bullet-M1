// SPDX-License-Identifier: GPL-2.0
/*
 * Hold the T6001 (Apple M1 Max) PMP AGX PS-REQ bit 9 bandwidth vote while loaded.
 * Workaround for drm_aurora not yet calling apple_pmp_agx_activity_begin()/end()
 * around in-flight Tier 3 GPU operations (see <linux/soc/apple/pmp-report.h>).
 */
#include <linux/module.h>
#include <linux/soc/apple/pmp-report.h>

static int __init agx_vote_hold_init(void)
{
	apple_pmp_agx_activity_begin();
	pr_info("agx_vote_hold: requested T6001 AGX PS-REQ bit 9 via apple_pmp_agx_activity_begin()\n");
	return 0;
}

static void __exit agx_vote_hold_exit(void)
{
	apple_pmp_agx_activity_end();
	pr_info("agx_vote_hold: released T6001 AGX PS-REQ bit 9 via apple_pmp_agx_activity_end()\n");
}

module_init(agx_vote_hold_init);
module_exit(agx_vote_hold_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("rusting-strata diagnostics");
MODULE_DESCRIPTION("Hold T6001 PMP AGX bandwidth vote while loaded (workaround for missing drm_aurora hook)");
