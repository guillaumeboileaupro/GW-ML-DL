# SPDX-License-Identifier: GPL-3.0-only
import unittest
from gw_ml_dl.posterior_metrics import draw_rank, rank_histogram


class RankTests(unittest.TestCase):
    def test_boundary_and_ties(self):
        rank = draw_rank(2,[1,2,2,3])
        self.assertEqual((rank.below,rank.equal,rank.total),(1,2,4))
        self.assertEqual([rank.randomized_rank(i) for i in range(3)],[1,2,3])
        self.assertEqual(draw_rank(0,[1,2]).randomized_rank(0),0)
        self.assertEqual(draw_rank(3,[1,2]).randomized_rank(0),2)

    def test_histogram_and_invalid(self):
        self.assertEqual(rank_histogram([0,2,2,4],4),(1,0,2,0,1))
        with self.assertRaises(ValueError):
            rank_histogram([5],4)
        with self.assertRaises(ValueError):
            draw_rank(0,[])
        with self.assertRaises(ValueError):
            draw_rank(1,[1]).randomized_rank(2)
