"""CAUSAL-003: version-stamped reuse and bounded dormant retention.

Opt-in exact integer DAG. The topology and operators are immutable. Revisions
are unbounded Python integers; each changed/materialized value gets a globally
new revision. A cached maximum parent revision is sufficient for validation
*after* all parents are current. No hash, wrapping epoch, or concurrency.
"""
from collections import OrderedDict
from heapq import heappop, heappush
from .causal_engine import Graph, _evaluate
from .dynamic_causal import DemandTransition


class RevisionCausalEngine:
    def __init__(self, graph, values, *, dormant_limit=None, square_bits=4096):
        if type(graph) is not Graph or type(values) not in (tuple, list) or len(values) != graph.inputs or any(type(v) is not int for v in values):
            raise ValueError('exact integer input vector and graph required')
        if dormant_limit is not None and (type(dormant_limit) is not int or dormant_limit < 0):
            raise ValueError('invalid dormant limit')
        if type(square_bits) is not int or square_bits < 1:
            raise ValueError('invalid square threshold')
        self._graph = graph
        self._limit = dormant_limit
        self._threshold = square_bits
        self._values = dict(enumerate(values))
        self._revisions = [0] * (graph.inputs + len(graph.nodes))
        self._seen = {}
        self._clock = 0
        self._children = {}
        self._dormant = OrderedDict()
        for i, node in enumerate(graph.nodes, graph.inputs):
            for p in node.parents:
                self._children.setdefault(p, []).append(i)
        self._live = set()
        self._outputs = ()
        self.tick = self.version = self.demand_version = 0
        self.select(graph.outputs)
        self.demand_version = 0

    @property
    def outputs(self): return self._outputs
    @property
    def live(self): return frozenset(self._live)
    @property
    def cached_nodes(self): return len(self._values)-self._graph.inputs
    @property
    def dormant_nodes(self): return self.cached_nodes-len(self._live)

    def read(self): return tuple(self._values[i] for i in self._outputs)

    def _cone(self, outputs):
        seen=set(); stack=list(outputs); n=self._graph.inputs
        while stack:
            i=stack.pop()
            if i<n or i in seen: continue
            seen.add(i); stack.extend(self._graph.nodes[i-n].parents)
        return seen

    def _stamp(self, node):
        rev=self._revisions; parents=node.parents
        if len(parents)==1: return rev[parents[0]]
        return max(rev[p] for p in parents)

    def _publish(self, i, v):
        if i not in self._values or self._values[i]!=v:
            self._clock+=1
            self._revisions[i]=self._clock
            self._values[i]=v
            return True
        return False

    def _drop(self,i):
        del self._values[i]
        del self._seen[i]
        self._dormant.pop(i,None)
        # Never reset the revision: rematerialization gets a fresh revision.

    def select(self, outputs):
        n=len(self._revisions)
        if (type(outputs) is not tuple or not outputs or any(type(i) is not int or not 0<=i<n for i in outputs) or len(set(outputs))!=len(outputs)):
            raise ValueError('invalid requested outputs')
        if outputs==self._outputs: return DemandTransition((),(),(),0)
        live=self._cone(outputs); evaluated=[]; reused=[]; equal=[]
        for i in sorted(live-self._live):
            self._dormant.pop(i,None)
            node=self._graph.nodes[i-self._graph.inputs]
            stamp=self._stamp(node)
            if i in self._seen and self._seen[i]==stamp:
                reused.append(i); continue
            v=_evaluate(node,self._values.__getitem__)
            if not self._publish(i,v): equal.append(i)
            self._seen[i]=stamp; evaluated.append(i)
        if self._limit is not None:
            # Score while all departing parents still exist. Exact threshold
            # is a frozen heuristic, not a measured cost estimate.
            departing=sorted(self._live-live)
            keep={i for i in departing if self._graph.nodes[i-self._graph.inputs].op=='square' and self._values[self._graph.nodes[i-self._graph.inputs].parents[0]].bit_length()>=self._threshold}
            for i in departing:
                if i in keep: self._dormant[i]=None
                else: self._drop(i)
            while len(self._dormant)>self._limit:
                i,_=self._dormant.popitem(last=False); self._drop(i)
        self._live=live;self._outputs=outputs;self.demand_version+=1
        return DemandTransition(tuple(evaluated),tuple(reused),tuple(equal),0)

    def apply(self, patch):
        if type(patch) is not dict: raise TypeError('exact dict required')
        changed={}
        for i,v in patch.items():
            if type(i) is not int or not 0<=i<self._graph.inputs: raise IndexError('input index out of range')
            if type(v) is not int: raise TypeError('exact integer required')
            if self._values[i]!=v: changed[i]=v
        self.tick+=1;self.version+=bool(changed)
        queue=[];scheduled=set()
        def enqueue(i):
            for c in self._children.get(i,()):
                if c in self._live and c not in scheduled:
                    scheduled.add(c);heappush(queue,c)
        for i,v in changed.items(): self._publish(i,v);enqueue(i)
        evaluated=[];equal=[]
        while queue:
            i=heappop(queue);node=self._graph.nodes[i-self._graph.inputs]
            self._seen[i]=self._stamp(node)
            v=_evaluate(node,self._values.__getitem__);evaluated.append(i)
            if self._publish(i,v): enqueue(i)
            else: equal.append(i)
        return DemandTransition(tuple(evaluated),(),tuple(equal),0)
