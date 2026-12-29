import unittest
from itertools import islice


class BindingTest(unittest.TestCase):
    def test_quartets(self):
        from binding_data import dataset
        for split in ('train','language','same'):
            group = list(islice(dataset(split),4))
            for i,r in enumerate(group):
                self.assertEqual(r['gold']==group[i^1]['gold'],split=='same')
                self.assertEqual(r['proof'],group[i^2]['proof'])
                self.assertNotEqual(r['query_first'],group[i^2]['query_first'])

    def test_masks(self):
        import torch
        from binding_train import masks
        start,end = torch.tensor([0,3]),torch.tensor([3,7])
        b,t,s = masks(9,start,end)
        self.assertTrue(torch.equal((b.int()+t+s), (torch.arange(9)<=end[:,None]).int()))
        self.assertEqual(b.sum(1).tolist(),[0,3])
        self.assertEqual(t.sum(1).tolist(),[3,4])
        self.assertEqual(s.sum(1).tolist(),[1,1])
