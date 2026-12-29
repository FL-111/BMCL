import itertools
import unittest
import numpy as np
from src.data.generators.biased_2_common import bernoulli_product_gram


class GramTests(unittest.TestCase):
    def test_gram_matches_explicit_sets(self):
        q = np.array([[0.0, .2, .7], [.3, 0.0, .4], [.5, .1, 0.0]])
        sets = np.asarray(list(itertools.product([False, True], repeat=3)))
        t = np.where(sets[None,:,:], q[:,None,:], 1-q[:,None,:]).prod(-1)
        np.testing.assert_allclose(t.sum(1), 1.)
        np.testing.assert_allclose(bernoulli_product_gram(q), t @ t.T)
        self.assertTrue((np.linalg.eigvalsh(t @ t.T) > 0).all())


if __name__ == "__main__":
    unittest.main()
