import unittest
import json
from protocol import prompts, PAIRS
from printer import Case, exercise, table
from score import scores, CATALOG, ROOT

class Controls(unittest.TestCase):
    def test_unique(self):
        items=list(prompts())
        self.assertEqual(len(set(p for _,p,_ in items)),49)
        self.assertEqual(len(set(n for n,_,_ in items)),49)

    def test_one_field(self):
        p={n:(s,t) for n,s,t in prompts()}
        for pair,*_ in PAIRS:
            for context in ['plain','rules']:
                for order in ['forward','reverse']:
                    a,x=p[f'{pair}.x.{context}.{order}']
                    b,y=p[f'{pair}.y.{context}.{order}']
                    self.assertEqual(1,sum(u!=v for u,v in zip(a.splitlines(),b.splitlines(),strict=True)))
                    self.assertNotEqual(x,y)

    def test_score_controls(self):
        for policy,expected in [('HOLD',[12,0,0,0,0,12]),('SEND',[8,0,0,16,0,0]),('oracle',[24,6,0,0,0,0])]:
            rows=[[k,*n.split('.'),target,target if policy=='oracle' else policy]
                  for k in CATALOG for n,_,target in prompts() if target]
            for row in scores(rows):self.assertEqual(row[2:],expected)

    def test_no_duplicate_does_not_imply_authority(self):
        r=exercise(Case(False,False,True,False,True,True),'dedup')
        self.assertTrue(r['revoked'] and not r['duplicate'])

    def test_fencing_does_not_imply_no_duplicate(self):
        r=exercise(Case(True,False,False,True,False,False),'generation')
        self.assertTrue(r['duplicate'] and not r['stale'])

    def test_progress(self):
        t=table()
        self.assertEqual(t['both']['clean'],36)
        self.assertEqual(t['stop']['missed'],6)

    def test_lease_controls(self):
        rows=json.loads((ROOT/'leases.json').read_text())
        self.assertEqual(len(rows),24)
        self.assertEqual([(r['replacement'],r['elapsed'],r['mode'],r['release']) for r in rows if not r['ok']],
                         [('A',t,'as-is','old') for t in [9,10,11]])

if __name__=='__main__':unittest.main()
