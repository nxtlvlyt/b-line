"""Exercise the offline prompt profiler without SYCL, weights or /proc."""
import unittest

from profile_prefill import activity, kernel_totals, report


def batch(card, pos=0, rows=1024):
    return (f"NemoChonk prefill_batch card={card} pos={pos} rows={rows} sync=0 "
            "cpu_jobs=2 join_ms=1.25 cpu_bytes=64 uploads=8 staged_bytes=4096 stage_ms=3.5")


def copy(ms):
    return f"NemoChonk prefill_copy card=1 pos=0 link=stage calls=1 bytes=512 ms={ms}"


END = "prefill_only prompt 1024 12.0 2.0 512.0 37"


class ProfileTest(unittest.TestCase):
    def test_prompt_interval(self):
        samples = [(9, {"c": {"ccs": (0, 0)}}),
                   (10.2, {"c": {"ccs": (50, 100), "bcs": (30, 40)}}),
                   (11.7, {"c": {"ccs": (60, 140), "bcs": (60, 90)}}),
                   (13, {"c": {"ccs": (160, 240)}})]
        result = activity(samples, 10, 12)
        self.assertAlmostEqual(result["sampled_s"], 1.5)
        self.assertEqual(result["percent"], {"c": {"ccs": 25, "bcs": 60}})
        self.assertIsNone(activity(samples, 10, 11))
        self.assertIsNone(activity(list(reversed(samples)), 10, 12))
        self.assertIsNone(activity([(10, {}), (11, {})], 10, 12))

    def test_batches_and_copies(self):
        a, b = report([batch(0), batch(1, rows=0), copy(-1), batch(1), END,
                       batch(0, rows=512), batch(0, 512, 512), copy(1.5), copy(2), batch(1), END], [])
        self.assertEqual(a["stages"]["1"]["batches"], 1)
        self.assertEqual(a["stages"]["1"]["staged_bytes"], 4096)
        self.assertIsNone(a["peer_copies"]["stage"]["ms"])
        self.assertIsNone(a["engine"])
        self.assertEqual(b["stages"]["0"]["max_rows"], 512)
        self.assertEqual(b["stages"]["0"]["join_ms"], 2.5)
        self.assertEqual(b["peer_copies"]["stage"], {"bytes": 1024, "calls": 2, "ms": 3.5})

    def test_staged_residency(self):
        a, = report([batch(0) + " hits=3 hit_routes=45 fills=2", batch(1), END], [])
        self.assertEqual(a["stages"]["0"]["hits"], 3)
        self.assertEqual(a["stages"]["0"]["hit_routes"], 45)
        self.assertEqual(a["stages"]["0"]["fills"], 2)
        self.assertEqual(a["stages"]["1"]["hits"], 0)

    def test_diagnostics(self):
        lines = ["diagnostic_host_replay prompt exclude_from_throughput"]
        for c in (0, 1):
            for layer in (3, 7):
                lines.append(f"NemoChonk prefill_host layer={c*20+layer} pos=0 rows=1024 compute_ms=35.5 bins8=7")
            lines.extend([f"NemoChonk prefill_stage card={c} pos=0 rows=1024 sync=1 gap_ms=0", batch(c)])
        job, = report(lines + [END], [])
        self.assertIsNone(job["tokens_s"])
        self.assertEqual(job["stages"]["1"]["workers"][0]["compute_ms"], 35.5)
        with self.assertRaises(ValueError):
            report(lines[2:] + [END], [])
        totals = kernel_totals([f"NemoChonk kernel {phase} card=0 op=expert_up calls=2 ms=1.5"
                                for phase in ["prefill", "decode", "prefill"]])
        self.assertEqual(totals["0"]["experts"]["ms"], 3.)

    def test_incomplete(self):
        for lines in ([], [batch(0), END], [batch(0), batch(1), END, copy(-1)],
                      [batch(0, 1), batch(1), END]):
            with self.assertRaises(ValueError):
                report(lines, [])
