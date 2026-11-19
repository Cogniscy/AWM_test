import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
class FormalB1TrainingTests(unittest.TestCase):
    def test_shared_optimizer_updates_match_across_capture_lengths(self):
        from train_formal_b1 import captured_step, optimizer_step, SharedPredictor

        torch.manual_seed(17)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = SharedPredictor(16, 42, width=16, depth=1).cuda()
            captured = SharedPredictor(16, 42, width=16, depth=1).cuda()
            captured.load_state_dict(eager.state_dict())
            opt_eager, opt_captured = (
                torch.optim.Adam(model.parameters(), lr=.001, capturable=True)
                for model in (eager, captured)
            )
            cache = {}
            lengths = [2, 3, 4, 1, 2, 3, 4, 2, 3, 1, 4, 2, 3] * 3
            for step, length in enumerate(lengths):
                source = torch.rand(32, 16, device="cuda")
                target = torch.rand_like(source)
                actions = torch.randint(42, (32, length), device="cuda")
                expected = optimizer_step(eager, opt_eager, source, actions, target)
                if step < 3:
                    observed = optimizer_step(captured, opt_captured, source, actions, target)
                else:
                    observed = captured_step(cache, captured, opt_captured, source, actions, target)
                torch.testing.assert_close(expected, observed)
            for expected, observed in zip(eager.parameters(), captured.parameters(), strict=True):
                torch.testing.assert_close(expected, observed)
                self.assertEqual(int(opt_captured.state[observed]["step"].item()), len(lengths))
