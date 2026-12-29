from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.stage2.revision import (
    restricted_log_softmax, prepare_training_q, save_training_q,
    verify_saved_training_q, check_revision_provenance,
)
from src.stage2.loss import SetLikelihoodLoss


class TheoryRevisionTests(unittest.TestCase):
    def test_legacy_log_softmax_and_gradient(self):
        x = torch.tensor([[1.0, -3.0, 2.0]], requires_grad=True)
        original = F.log_softmax(x, dim=1)
        revised = restricted_log_softmax(x, 0.0)
        self.assertTrue(torch.equal(original, revised))
        g1, = torch.autograd.grad(original.square().sum(), x, retain_graph=True)
        g2, = torch.autograd.grad(revised.square().sum(), x)
        self.assertTrue(torch.equal(g1, g2))

    def test_restricted_probability_floor_and_argmax(self):
        x = torch.tensor([[1000., -1000., 3.], [-100., -50., 0.]], dtype=torch.float64,
                         requires_grad=True)
        gamma = .001
        p = restricted_log_softmax(x, gamma).exp()
        torch.testing.assert_close(p, (1-gamma)*x.softmax(1) + gamma/3)
        self.assertTrue(torch.all(p >= gamma/3 - 1e-15))
        torch.testing.assert_close(p.sum(1), torch.ones(2, dtype=x.dtype))
        self.assertTrue(torch.equal(p.argmax(1), x.argmax(1)))
        (-p.log().mean()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_estimated_projection_preserves_source_and_diagonal(self):
        q = np.array([[0., 0., 1.], [.3, 0., 3e-7], [.2, .4, 0.]])
        before = q.copy()
        used, meta = prepare_training_q(q, q_source="estimated", epsilon=1e-6)
        np.testing.assert_array_equal(q, before)
        np.testing.assert_array_equal(used.diagonal(), np.zeros(3))
        off = used[~np.eye(3, dtype=bool)].astype(np.float64)
        self.assertTrue(np.all((off >= 1e-6) & (off <= 1-1e-6)))
        self.assertEqual(meta["q_projection_changed_entries"], 3)
        self.assertEqual(used[1, 0], np.float32(.3))
        self.assertEqual(used[2, 0], np.float32(.2))

    def test_oracle_and_legacy_leave_structural_zeros(self):
        q = np.array([[0., 0., 1.], [.3, 0., .5], [.2, .4, 0.]])
        for source, epsilon in (("oracle", 1e-6), ("estimated", 0.0)):
            used, info = prepare_training_q(q, q_source=source, epsilon=epsilon)
            np.testing.assert_array_equal(used, q.astype(np.float32))
            self.assertEqual(info["q_projection_changed_entries"], 0)

    def test_invalid_inputs_are_rejected(self):
        for gamma in (-.01, 1., float("nan")):
            with self.assertRaises(ValueError):
                restricted_log_softmax(torch.zeros(1, 3), gamma)
        for q in (np.array([[0., np.nan], [.1, 0.]]),
                  np.array([[1., .1], [.2, 0.]]),
                  np.array([[0., -.1], [.1, 0.]])):
            with self.assertRaises(ValueError):
                prepare_training_q(q, q_source="estimated", epsilon=1e-6)

    def test_all_proper_sets_have_finite_estimated_loss(self):
        raw = np.array([[0., 0., 1.], [.3, 0., 0.], [1., .4, 0.]])
        q, _ = prepare_training_q(raw, q_source="estimated", epsilon=1e-6)
        z = torch.tensor([x for x in itertools.product((0,1), repeat=3) if sum(x)<3])
        logits = torch.linspace(-9., 9., z.numel(), dtype=torch.float64).reshape(z.shape)
        logits.requires_grad_()
        loss = SetLikelihoodLoss(torch.from_numpy(q), gamma=.01, reduction="none")(logits, z)
        t = torch.where(z[:, None, :].bool(), torch.tensor(q, dtype=logits.dtype)[None, :, :],
                        1-torch.tensor(q, dtype=logits.dtype)[None, :, :]).prod(-1)
        probs = (1-.01)*logits.softmax(1) + .01/3
        torch.testing.assert_close(loss, -(t*probs).sum(1).log(), atol=2e-6, rtol=2e-6)
        loss.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


    def test_saved_matrix_provenance_and_pairing(self):
        q = np.array([[0., 0.], [1., 0.]])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            used, meta = save_training_q(path, q, q_source="estimated", epsilon=1e-6)
            run = {"q_source":"estimated", "gamma":.001, "q_epsilon":1e-6, **meta}
            np.testing.assert_array_equal(verify_saved_training_q(path, run, raw_q=q), used)
            check_revision_provenance(run, run, run)
            with self.assertRaises(ValueError):
                check_revision_provenance(run, {**run, "gamma":.01})
            with self.assertRaises(ValueError):
                check_revision_provenance(run, run, {**run, "Q_used_array_sha256":"bad"})
            np.save(path/"Q_used.npy", q.astype(np.float32))
            with self.assertRaises(ValueError):
                verify_saved_training_q(path, run)
            self.assertIsNone(verify_saved_training_q(path, {}))


if __name__ == "__main__":
    unittest.main()
