"""Check NemoChonk server cache defaults through the host-only planner."""

import json
import os
import subprocess
import unittest


@unittest.skipUnless(os.getenv("XEN_NEMO_TEST_SERVER") and os.getenv("XEN_NEMO_TEST_MODEL"),
                     "set XEN_NEMO_TEST_SERVER and XEN_NEMO_TEST_MODEL")
class PrefixPlanTest(unittest.TestCase):
    def plan(self, *flags, chunk=128, kv="int8-v4", **settings):
        cmd = [
            os.environ["XEN_NEMO_TEST_SERVER"], "--plan",
            "--model", os.environ["XEN_NEMO_TEST_MODEL"],
            "--slots", "1", "--context", "32768", "--kv", kv,
            "--drafter", "0", "--graphs", "0", "--lookup", "0",
            "--prefill-chunk", str(chunk), *flags,
        ]
        # Keep the caller's experimental settings out of unrelated planner cases.
        env = {k: v for k, v in os.environ.items() if not k.startswith("XEN_NEMO_")}
        env.update(settings)
        result = json.loads(subprocess.check_output(cmd, text=True, timeout=60, env=env, stderr=subprocess.PIPE))
        self.assertEqual(result["arch"], "nemochonk")
        return result

    def check_cache(self, *extra, chunk=128):
        def plan(*flags):
            return self.plan(*extra, *flags, chunk=chunk)["prefix_gib"]

        default = plan()
        self.assertGreater(default, 0)
        self.assertEqual(default, plan("--prefix-cache", "1", "--prefix-cache-gib", "1"))
        self.assertEqual(plan("--prefix-cache", "0"), 0)

    def test_kv_formats(self):
        packed, fp16 = self.plan(), self.plan(kv="fp16")
        self.assertGreater(fp16["kv_gib"], packed["kv_gib"])
        for key in ("kv_tokens", "weights_gib", "hot_gib", "state_gib"):
            self.assertEqual(fp16[key], packed[key])
        # The shared CLI accepts bf16, but this backend cannot serve it.
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.plan(kv="bf16")
        self.assertIn("NemoChonk Preview supports --kv", error.exception.stderr)

    def test_streamed_kv(self):
        control = self.plan()
        for value in ("0", "32768"):
            self.assertEqual(self.plan(XEN_NEMO_KV_SLOTS=value)["kv_gib"], control["kv_gib"])
        streamed = self.plan(XEN_NEMO_KV_SLOTS="16384")
        maps = 4 * (32768 + 3 * 16384 + 2)
        self.assertAlmostEqual(control["kv_gib"] - streamed["kv_gib"], 4 * (16384 * 404 - maps) / 2**30, delta=.001)
        self.assertAlmostEqual(streamed["pinned_gib"] - control["pinned_gib"], 8 * 32768 * 404 / 2**30, delta=.001)
        self.assertEqual(streamed["kv_tokens"], control["kv_tokens"])
        for kv, value in (("fp16", "16384"), ("int8-v4", "8192"), ("int8-v4", "16384x")):
            with self.subTest(kv=kv, slots=value), self.assertRaises(subprocess.CalledProcessError) as error:
                self.plan(kv=kv, XEN_NEMO_KV_SLOTS=value)
            self.assertIn("XEN_NEMO_KV_SLOTS", error.exception.stderr)

    def test_pipelined(self):
        self.check_cache(chunk=1024)
        self.check_cache(chunk=4096)

    def test_split_prompt_plan(self):
        def wide(split):
            return self.plan(chunk=4096, XEN_NEMO_BATCH="1024", XEN_NEMO_TP_BACKBONE="1",
                             XEN_NEMO_INT8="1", XEN_NEMO_TP_GDP="1", XEN_NEMO_SPLIT_PREFILL=split)

        tp, hybrid = wide("0"), wide("1")
        # The authenticated target index has the same sharded byte count
        # on each owner. Only the upper planes acquire a second copy.
        self.assertAlmostEqual(hybrid["weights_gib"] - tp["weights_gib"], 0.9031, delta=0.002)
        self.assertLess(hybrid["scratch_gib"], tp["scratch_gib"])
        for key in ("kv_gib", "state_gib", "hot_gib", "prefix_gib"):
            self.assertEqual(hybrid[key], tp[key])

    def test_overlap_requires_independent_batches(self):
        # Invalid on every layout. No device access or weight load is necessary.
        options = dict(XEN_NEMO_OVERLAP_BATCHES="1", XEN_NEMO_BATCH="512",
                       XEN_NEMO_TP_BACKBONE="1", XEN_NEMO_SPLIT_PREFILL="1",
                       XEN_NEMO_TP_EXPERTS="0", XEN_NEMO_HOST_WORKER="1")
        for reason, chunk, worker in (("one batch", 128, "1"), ("no worker", 4096, "0")):
            with self.subTest(reason=reason), self.assertRaises(subprocess.CalledProcessError) as error:
                self.plan(chunk=chunk, **dict(options, XEN_NEMO_HOST_WORKER=worker))
            self.assertIn("XEN_NEMO_OVERLAP_BATCHES", error.exception.stderr)

    def test_expert_a8_buffers(self):
        def wide(enabled):
            return self.plan(chunk=4096, XEN_NEMO_BATCH="512", XEN_NEMO_TP_EXPERTS="0",
                             XEN_NEMO_EP="0", XEN_NEMO_OVERLAP_EP="0", XEN_NEMO_SWITCH_EP="0",
                             XEN_NEMO_EXPERT_A8=enabled)

        control, guarded = wide("0"), wide("1")
        expected = 512 * 10 * (2 * 4096 + 32 * 4) / 2**30
        self.assertAlmostEqual(guarded["scratch_gib"] - control["scratch_gib"], expected, delta=0.002)
        self.assertEqual(guarded["weights_gib"], control["weights_gib"])

    def test_staging_buffers(self):
        def wide(stage, keep="0"):
            return self.plan(chunk=4096, XEN_NEMO_BATCH="1024", XEN_NEMO_STAGE=stage,
                             XEN_NEMO_HOT_MAP="", XEN_NEMO_STAGE_KEEP=keep)

        control, staged = wide("0"), wide("1")
        factor = int(control["hot_experts"] < control["experts_total"])
        # Two slabs per device, two devices. The device scratch column
        # reports one card and includes hidden and projected rows as well.
        self.assertAlmostEqual(staged["pinned_gib"] - control["pinned_gib"], factor * 0.199, delta=0.002)
        self.assertAlmostEqual(staged["scratch_gib"] - control["scratch_gib"], factor * 0.145, delta=0.002)

        cached = wide("1", "32")
        layers = (control["experts_total"] - control["hot_experts"]) // 1024
        self.assertAlmostEqual(cached["scratch_gib"] - staged["scratch_gib"], layers * 0.09966, delta=0.002)
        self.assertEqual(cached["pinned_gib"], staged["pinned_gib"])

    def test_direct(self):
        self.check_cache()

    @unittest.skipUnless(os.getenv("XEN_NEMO_TEST_MTP"), "set XEN_NEMO_TEST_MTP")
    def test_mtp(self):
        self.check_cache("--mtp", os.environ["XEN_NEMO_TEST_MTP"], "--mtp-depth", "3")
