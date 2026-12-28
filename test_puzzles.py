import unittest
from puzzles import oracle, generate


class Tests(unittest.TestCase):
    def test_oracle(self):
        edges = [('a','b',0),('b','x',1),('c','x',-1)]
        self.assertEqual(oracle(edges[::-1],'a','x'),(1,['a','b','x']))
        for addition in [edges[:1], [('a','x',-1)], [('b','a',0)], [('x','z',0)]]:
            self.assertRaises(ValueError,oracle,edges+addition,'a','x')
        self.assertRaises(ValueError,oracle,edges,'z','x')

    def test_quartets(self):
        rows = list(generate('smoke'))
        for i in range(0,len(rows),4):
            a,b,c,d = [r['gold'] for r in rows[i:i+4]]
            self.assertEqual((a,b),(c,d))
            self.assertNotEqual(a,b)
