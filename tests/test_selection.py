import unittest
import torch

from selection import (
    assign_pilot_slots,
    initial_probe_mask,
    random_mask,
    score_guided_indices,
    score_guided_mask,
)


class SelectionTests(unittest.TestCase):
    def test_random_mask_has_p_distinct_positions(self):
        mask = random_mask(3, 4, device=torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (3, 64, 1, 4, 4))
        self.assertTrue(torch.all(mask.sum(dim=(-1, -2)) == 4))

    def test_rank_shift_has_one_position(self):
        scores = torch.rand(2, 64, 1, 4, 4)
        mask = score_guided_mask(scores, 1)
        self.assertTrue(torch.all(mask.sum(dim=(-1, -2)) == 1))

    def test_stratified_has_p_distinct_positions(self):
        scores = torch.rand(2, 64, 1, 4, 4)
        mask = score_guided_mask(scores, 8)
        self.assertTrue(torch.all(mask.sum(dim=(-1, -2)) == 8))

    def test_cyclic_slot_assignment(self):
        scores = torch.rand(2, 64, 1, 4, 4)
        indices = score_guided_indices(scores, 3)
        slots = assign_pilot_slots(indices, total_slots=8)
        self.assertEqual(tuple(slots.shape), (2, 64, 8, 4, 4))
        self.assertTrue(torch.all(slots.sum(dim=(-1, -2)) == 1))
        self.assertTrue(torch.equal(slots[:, :, 0], slots[:, :, 3]))
        self.assertTrue(torch.equal(slots[:, :, 1], slots[:, :, 4]))
        self.assertTrue(torch.equal(slots[:, :, 2], slots[:, :, 5]))

    def test_initial_probe_modes(self):
        random_probe = initial_probe_mask(2, training=True, device=torch.device("cpu"))
        fixed_probe = initial_probe_mask(2, training=False, device=torch.device("cpu"))
        self.assertTrue(torch.all(random_probe.sum(dim=(-1, -2)) == 1))
        self.assertTrue(torch.all(fixed_probe[..., 0, 0] == 1))
        self.assertEqual(int(fixed_probe.sum()), 2 * 64)


if __name__ == "__main__":
    unittest.main()
