"""Symbolic projections use the whole bound graph, never a folded observation."""
from copy import deepcopy
import unittest

from bi_layer_agent.bi_layer_graph import BiLayerEvidenceGraph
from bi_layer_agent.readout import readout
from bi_layer_agent.schema import (
    FoldedTripleBinding, QueryEdge, TemporalFact, TimeSpan, NEG_INF, parse_span,
)


def events(*rows):
    graph = BiLayerEvidenceGraph(0, "unrelated question", "?ignored")
    for i, dates in enumerate(rows, 1):
        key = f"e{i}"
        binding = FoldedTripleBinding(f"A{i}", "R", "X", [parse_span(*s) for s in dates])
        graph.edges[key] = QueryEdge(key, binding.subj, "R", "X", "BOUND", [binding])
    return graph


class StructuralReadout(unittest.TestCase):
    def test_project_every_bound_value_in_original_order_without_reparsing_text(self):
        g = BiLayerEvidenceGraph.from_init("no labels", {
            "target": "?x", "edges": [{"id": "e", "s": "A", "r": "R", "o": "?x"}]})
        names = [f"Entity {i}, Inc." for i in range(87)]
        facts = [TemporalFact(i, "A", "R", name, parse_span("2001-02-03"))
                 for i, name in enumerate(names + names[:3])]
        g.evidence_cache = {"e": {"g1": facts}}
        g.evidence_directions = {"e": {"g1": "out"}}
        g = g.evolve([{"op": "bind_group", "edge_id": "e", "group_id": "g1"}])
        g.timeline_enabled = False
        before = deepcopy(g)
        for selector in ({"var": "?x"}, {"edge_id": "e"}, {"edge_id": "e", "field": "o"}):
            self.assertEqual(readout(g, {"op": "project", **selector}), names)
        self.assertEqual(readout(g, {"op": "project", "edge_id": "e", "field": "r"}), ["R"])
        with self.assertRaisesRegex(ValueError, "disabled"):
            readout(g, {"op": "endpoint", "field": "ts", "edge_id": "e"})
        self.assertEqual(g, before)

    def test_projection_follows_variable_after_reversing_edge(self):
        graph = BiLayerEvidenceGraph.from_init("Who?", {
            "target": "?x", "edges": [{"id": "e", "s": "A", "r": "R", "o": "?x"}]})
        graph.evidence_cache = {"e": {"g1": [TemporalFact(1, "B", "R", "A", parse_span("2000"))]}}
        graph.evidence_directions = {"e": {"g1": "in"}}
        graph = graph.evolve([{"op": "bind_group", "edge_id": "e", "group_id": "g1"}])
        self.assertEqual(graph.edges["e"].subj, "?x")
        op = dict(op="project", edge_id="e", var="?x")
        for field in ("s", "o"):
            self.assertEqual(readout(graph, dict(op, field=field)), ["B"])
        self.assertEqual(readout(graph, dict(op="project", edge_id="e", field="o")), ["A"])
        with self.assertRaises(ValueError):
            readout(graph, dict(op, var="?unknown", field="s"))
        with self.assertRaises(ValueError):
            readout(graph, dict(op, field="bogus"))

    def test_join_variable_across_different_endpoint_roles(self):
        g = events([("2000",)], [("2001",)])
        left, right = g.edges.values()
        left.obj = right.subj = "?person"
        left.bindings.extend(FoldedTripleBinding("A", "R", v, [parse_span("2000")])
                             for v in ["P", "Q"])
        right.bindings.extend(FoldedTripleBinding(v, "R", "X", [parse_span("2001")])
                              for v in ["Q", "P"])
        self.assertEqual(readout(g, {"op": "project", "var": "?person"}), ["P", "Q"])
        right.bindings = right.bindings[:1]
        with self.assertRaisesRegex(ValueError, "Empty"):
            readout(g, {"op": "project", "var": "?person"})
        self.assertEqual(readout(g, {"op": "project", "var": "?person", "edge_id": "e1"}),
                         ["X", "P", "Q"])

    def test_strict_schema_and_binding_checks(self):
        g = events([("2000",)], [("2001",)])
        g.edges["e2"].status = "PRUNED"
        for spec in (None, {}, {"op": "guess"}, {"op": "project", "var": "?unknown"},
                     {"op": "project", "edge_id": "e2", "field": "s"},
                     {"op": "project", "edge_id": "e1", "field": "subj"},
                     {"op": "project", "edge_id": "e1", "field": "o", "answer": "injected"},
                     {"op": "duration", "edges": ["e1", "e1"]},
                     {"op": "duration", "edge_id": "e1", "edges": ["e1"]},
                     {"op": "duration", "edge_id": "e1", "format": "unknown"},
                     {"op": "sum_duration", "edge_id": "e1", "merge": "true"},
                     {"op": "rank", "edge_id": "e1", "by": "ts", "field": "o", "k": True},
                     {"op": "endpoint", "edge_id": "e1", "field": "question"},
                     {"op": "intersection", "edges": ["e1", "e2"]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                readout(g, spec)


class TimelineReadout(unittest.TestCase):
    def test_raw_and_granular_endpoints_open_labels_and_negative_year(self):
        g = events([("-0044-03-15", "0042-06-03")])
        op = {"op": "endpoint", "field": "ts", "edge_id": "e1"}
        self.assertEqual(readout(g, op), ["-0044-03-15"])
        self.assertEqual(readout(g, dict(op, format="year")), ["-0044"])
        self.assertEqual(readout(g, dict(op, format="month")), ["-0044-03"])
        b = g.edges["e1"].bindings[0]
        b.spans = [TimeSpan(NEG_INF, b.spans[0].te, "Beginning of Time", "42-06-03")]
        self.assertEqual(readout(g, op), ["Beginning of Time"])
        self.assertEqual(readout(g, dict(op, field="te")), ["42-06-03"])
        self.assertEqual(readout(g, {"op": "duration", "edge_id": "e1"}), ["forever"])
        self.assertEqual(readout(g, {"op": "sum_duration", "edge_id": "e1", "reduce": "mean"}),
                         ["forever"])
        self.assertEqual(readout(g, {"op": "duration", "edge_id": "e1", "format": "difference"}),
                         ["42-06-03 - Beginning of Time"])

    def test_elapsed_days_across_leap_day_and_explicit_aggregation(self):
        g = events([("2000-02-28", "2000-03-01")], [("2000-02-29", "2000-03-03")])
        op = {"op": "sum_duration", "edges": ["e1", "e2"], "format": "number"}
        self.assertEqual(readout(g, op), ["5"])
        self.assertEqual(readout(g, dict(op, merge=True)), ["4"])
        self.assertEqual(readout(g, dict(op, reduce="mean", format="days")), ["2 days"])
        self.assertEqual(readout(g, dict(op, format="ymd")),
                         ["0 years, 0 months, 5 days, 0 hours, 0 minutes, 0 seconds"])
        self.assertEqual(readout(g, dict(op, op="intersection", format="days")), ["1 days"])
        self.assertEqual(readout(g, dict(op, op="union", format="range")),
                         ["2000-02-28 and 2000-03-03"])

    def test_touching_and_disconnected_occurrences_never_fill_a_gap(self):
        g = events([("2000-01-01", "2000-01-05"), ("2000-01-09", "2000-01-10")],
                   [("2000-01-05", "2000-01-06")])
        op = {"op": "intersection", "edges": ["e1", "e2"]}
        self.assertEqual(readout(g, op), ["(2000-01-05, 2000-01-05)"])
        self.assertEqual(readout(g, dict(op, format="number")), ["0"])
        self.assertEqual(readout(g, dict(op, op="union")), ["No Answer"])
        self.assertEqual(readout(g, dict(op, op="union", components=False)), ["No Answer"])
        self.assertEqual(readout(g, dict(op, op="union", components=True)),
                         ["(2000-01-01, 2000-01-06)", "(2000-01-09, 2000-01-10)"])
        g.edges["e2"].bindings[0].spans = [parse_span("2000-01-07")]
        self.assertEqual(readout(g, op), ["No Answer"])

    def test_empty_topology_does_not_hide_invalid_readouts(self):
        g = events([("2001-01-01",)], [("2001-02-02",)])
        for operation in ("intersection", "union"):
            op = dict(op=operation, edges=["e1", "e2"])
            self.assertEqual(readout(g, op), ["No Answer"])
            for spec in (dict(op, format="bogus"), dict(op, edges=["e1", "e1"]),
                         dict(op, components="false"), dict(op, edges=["e1", "unknown"])):
                with self.subTest(spec=spec), self.assertRaises(ValueError):
                    readout(g, spec)
        with self.assertRaises(ValueError):
            readout(g, dict(op="intersection", edge_id="e1"))
        g.edges["e2"].status = "EMPTY"
        with self.assertRaises(ValueError):
            readout(g, dict(op="union", edges=["e1", "e2"]))

    def test_target_rank_ties_and_sorted_projection(self):
        g = events([("2000-02-01", "2000-03-01")], [("2000-01-01", "2000-01-02")],
                   [("2000-01-01", "2000-04-01")])
        op = {"op": "rank", "edges": ["e1", "e2", "e3"], "by": "ts"}
        self.assertEqual(readout(g, dict(op, target="e1")), ["3"])
        self.assertEqual(readout(g, dict(op, target="e3")), ["1"])
        self.assertEqual(readout(g, dict(op, target="e3", by="te")), ["3"])
        self.assertEqual(readout(g, dict(op, target="e1", by="duration")), ["2"])
        self.assertEqual(readout(g, dict(op, field="s", k=1)), ["A2", "A3"])
        self.assertEqual(readout(g, dict(op, field="edge_id", order="desc", by="duration")),
                         ["e3", "e1", "e2"])
        g.edges["e1"].bindings[0].spans.append(parse_span("2002"))
        with self.assertRaisesRegex(ValueError, "Filter"):
            readout(g, dict(op, target="e1"))
