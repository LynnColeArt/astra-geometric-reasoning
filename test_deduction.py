"""CPU checks for the independent path verifier and quartet edits."""
import unittest
from itertools import islice


class TestDeductions(unittest.TestCase):
    def test_labels(self):
        from deductions import dataset,example
        group = list(islice(dataset('gate'),4))
        self.assertEqual(group[0]['gold'],group[2]['gold'])
        self.assertNotEqual(group[0]['gold'],group[1]['gold'])
        for row in group:
            from corpus import enc
            text = ''.join(enc.decode(s) for s in example(row)[1])
            self.assertEqual(text,''.join(' '+v+'.' for v in row['proof'][1:-1]))
            self.assertNotIn(' not ',text)

    def test_wrong_witness(self):
        from deductions import dataset,check
        r = next(dataset('gate'))
        r['proof'][1] = 'unreachable'
        self.assertRaises(AssertionError,check,r)
