import random
import unittest
from alexpy.causal_engine import Graph, Node
from alexpy.causal_economics import RevisionCausalEngine
from test_dynamic_causal import oracle


def verify(e,g,v,o,limit):
    expected=oracle(g,v)
    closure=set(o)
    for i in reversed(range(g.inputs,len(expected))):
        if i in closure: closure.update(g.nodes[i-g.inputs].parents)
    live=closure-set(range(g.inputs))
    assert e.live==live and e.outputs==o
    assert e.read()==tuple(expected[i] for i in o)
    assert all(e._values[i]==expected[i] and e._seen[i]==max(e._revisions[p] for p in g.nodes[i-g.inputs].parents) for i in live)
    assert e.cached_nodes<=len(g.nodes)
    assert limit is None or e.dormant_nodes<=limit


class RevisionTests(unittest.TestCase):
    def test_nonmax_parent_change(self):
        g=Graph(2,(Node('sum',(0,1)),),(2,))
        e=RevisionCausalEngine(g,[1,2]);e.select((0,));e.apply({1:10});e.select((2,));e.select((0,));e.apply({0:7});t=e.select((2,))
        self.assertEqual(t.evaluated,(2,));self.assertEqual(e.read(),(17,))

    def test_aba_conservative(self):
        g=Graph(1,(Node('square',(0,)),),(1,));e=RevisionCausalEngine(g,[4]);e.select((0,));e.apply({0:5});e.apply({0:4});t=e.select((1,))
        self.assertEqual(t.evaluated,(1,));self.assertEqual(t.equal_boundary,(1,));self.assertEqual(e.read(),(16,))

    def test_equal_boundary_preserves_descendant_stamp(self):
        g=Graph(1,(Node('square',(0,)),Node('sum',(1,))),(2,));e=RevisionCausalEngine(g,[4]);e.select((0,));e.apply({0:-4});t=e.select((2,))
        self.assertEqual(t.evaluated,(1,));self.assertEqual(t.reused,(2,));self.assertEqual(e.read(),(16,))

    def test_evicted_parent_never_reuses_stale_child(self):
        g=Graph(1,(Node('sum',(0,)),Node('square',(1,))),(2,));e=RevisionCausalEngine(g,[9],dormant_limit=1,square_bits=1);e.select((0,));self.assertEqual(e.dormant_nodes,1);e.apply({0:7});t=e.select((2,));self.assertEqual(t.evaluated,(1,2));self.assertEqual(e.read(),(49,))

    def test_bounded_and_eviction(self):
        g=Graph(3,tuple(Node('square',(i,)) for i in range(3)),(3,));e=RevisionCausalEngine(g,[9,8,7],dormant_limit=1,square_bits=1)
        e.select((4,));e.select((5,));self.assertEqual(e.dormant_nodes,1);self.assertEqual(e.select((3,)).evaluated,(3,));verify(e,g,[9,8,7],(3,),1)
        self.assertEqual(e.select((5,)).reused,(5,))

    def test_validation(self):
        g=Graph(1,(Node('square',(0,)),),(1,));e=RevisionCausalEngine(g,[8]);before=(e._values.copy(),e._revisions.copy(),e._seen.copy(),e.tick,e.version,e.demand_version,e._clock,e.outputs)
        for p in ({0:7,1:8},{0:True},{False:3},[]):
            with self.assertRaises((IndexError,TypeError)):e.apply(p)
        for o in ((),(True,),(2,),[1],(1,1)):
            with self.assertRaises(ValueError):e.select(o)
        self.assertEqual(before,(e._values,e._revisions,e._seen,e.tick,e.version,e.demand_version,e._clock,e.outputs))
        e.apply({0:8});self.assertEqual(e.version,0)

    def test_random_dags(self):
        r=random.Random(73003)
        for _ in range(12):
            nodes=[]
            for i in range(8,88):
                op=r.choice(('sum','max','positive','square'));p=(r.randrange(8),) if op=='square' else tuple(r.sample(range(i),1 if op=='positive' else r.randint(1,5)));nodes.append(Node(op,p))
            g=Graph(8,tuple(nodes),(87,));v=[r.randrange(-10,11) for _ in range(8)];o=g.outputs
            engines=[(RevisionCausalEngine(g,v,dormant_limit=l,square_bits=1),l) for l in (None,0,4,16)]
            for step in range(100):
                if step%3:
                    p={i:r.randrange(-10,11) for i in r.sample(range(8),r.randrange(9))};
                    for i,x in p.items():v[i]=x
                    for e,l in engines:e.apply(p);verify(e,g,v,o,l)
                else:
                    o=tuple(r.sample(range(88),r.randrange(1,6)))
                    for e,l in engines:e.select(o);verify(e,g,v,o,l)

    def test_deep_and_unbounded_epoch(self):
        g=Graph(1,tuple(Node('positive',(i,)) for i in range(5000)),(5000,));e=RevisionCausalEngine(g,[1]);e._clock=2**64;e.select((0,));e.apply({0:0});e.select((5000,));self.assertEqual(e.read(),(0,));self.assertGreater(e._revisions[-1],2**64)

if __name__=='__main__':unittest.main()
