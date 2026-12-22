import unittest

import torch

from graphlearn_torch.utils import id2idx


class IdToIndexTest(unittest.TestCase):
  def test_empty_ids(self):
    for ids in ([], torch.empty(0, dtype=torch.int32)):
      with self.subTest(ids=ids):
        mapping = id2idx(ids)
        self.assertEqual(mapping.shape, (0,))
        self.assertEqual(mapping.dtype, torch.int64)
        self.assertEqual(mapping.device.type, 'cpu')

  def test_nonempty_ids(self):
    mapping = id2idx([3, 0, 2])
    self.assertEqual(mapping[[3, 0, 2]].tolist(), [0, 1, 2])


if __name__ == '__main__':
  unittest.main()
