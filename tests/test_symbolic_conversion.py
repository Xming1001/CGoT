"""Only equivalent terminal actions may replace the original training text."""
import unittest
from copy import deepcopy

from bi_layer_agent.readout import readout
from bi_layer_agent.schema import FoldedTripleBinding, parse_span
from bi_layer_agent.symbolic_conversion import choose_readout
from tests.test_readout import events


class SymbolicConversionTests(unittest.TestCase):
    def test_projection_preserves_all_values_and_graph(self):
        graph = events([("2001-01-01",)])
        edge = graph.edges["e1"]
        edge.obj = graph.target_expr = "?x"
        edge.bindings += [FoldedTripleBinding("A1", "R", "Y_Z", [parse_span("2001-01-02")])]
        original = deepcopy(graph)
        self.assertEqual(choose_readout(graph, ["Y Z", "X"]), {"op": "project", "var": "?x"})
        for missing in (["X"], ["X", "X", "Y_Z"], ["X", "Y_Z", "extra"]):
            self.assertIsNone(choose_readout(graph, missing))
        self.assertEqual(graph, original)

    def test_ranked_entity_extremum_keeps_ties_and_order(self):
        graph = events([("2001-01-01",)])
        edge = graph.edges["e1"]
        edge.obj = "?team"
        edge.bindings.append(FoldedTripleBinding("A1", "R", "Y", [parse_span("2001-01-02")]))
        graph.target_expr = "latest ?team by ts"
        spec = choose_readout(graph, ["Y"])
        self.assertEqual(spec, dict(op="rank", edge_id="e1", field="o", by="ts", order="desc", k=1))
        self.assertIsNone(choose_readout(graph, ["X"]))
        edge.bindings.append(FoldedTripleBinding("A1", "R", "Z", [parse_span("2001-01-02")]))
        self.assertIsNone(choose_readout(graph, ["Y"]))
        graph.target_expr = "all ?team sorted by ts descending"
        self.assertIsNone(choose_readout(graph, ["X", "Y", "Z"]))
        self.assertEqual(choose_readout(graph, ["Y", "Z", "X"])["op"], "rank")

    def test_target_controls_temporal_axis_and_operand(self):
        graph = events([("2000-02-28", "2000-03-01")], [("2000-03-01", "2000-03-06")])
        graph.target_expr = "e1.te"
        self.assertEqual(choose_readout(graph, ["2000-03-01"]),
                         {"op": "endpoint", "edge_id": "e1", "field": "te"})
        self.assertIsNone(choose_readout(graph, ["2000-02-28"]))
        self.assertIsNone(choose_readout(graph, ["2000-03-06"]))
        graph.target_expr = "month of e1"
        self.assertEqual(choose_readout(graph, ["2000-02"], hint="AnswerFormatHint: YYYY-MM")["format"],
                         "month")
        graph.target_expr = "rank of e2 by ts ascending"
        self.assertEqual(choose_readout(graph, ["2"])["target"], "e2")
        self.assertIsNone(choose_readout(graph, ["1"]))
        graph.edges["e2"].status = "PRUNED"
        self.assertIsNone(choose_readout(graph, ["2"]))

    def test_aggregate_requires_matching_operator(self):
        graph = events([("2000-02-28", "2000-03-01")], [("2000-03-01", "2000-03-05")])
        for expr, text, op in (
                ("interval of e1", "2000-02-28 and 2000-03-01", "duration"),
                ("duration of e1", "2000-03-01 - 2000-02-28", "duration"),
                ("intersection of e1 and e2", "(2000-03-01, 2000-03-01)", "intersection"),
                ("union of e1 and e2", "(2000-02-28, 2000-03-05)", "union"),
                ("total duration of e1 and e2", "6 days", "sum_duration"),
                ("average duration of e1 and e2", "3", "sum_duration")):
            with self.subTest(expr=expr):
                graph.target_expr = expr
                spec = choose_readout(graph, [text])
                self.assertEqual(spec["op"], op)
                self.assertEqual(readout(graph, spec), [text])
        self.assertIsNone(choose_readout(graph, ["6 days"]))
        self.assertIsNone(choose_readout(graph, ["2 days"]))

    def test_refusals_and_unexpressible_answers_remain_literal(self):
        graph = events([("2001-04-03",)], [("2001-04-05",)])
        graph.target_expr = "union of e1 and e2"
        for original in ([], ["No Answer"], ["null"], ["Yes"], ["longer"], ["(2001-04-03, 2001-04-05)"]):
            self.assertIsNone(choose_readout(graph, original))
        graph.target_expr = "?unknown"
        # Multiple possible concrete projections are not a reliable substitute.
        self.assertIsNone(choose_readout(graph, ["X"], hint="canonical name"))
        self.assertEqual(choose_readout(graph, ["A2"], hint="canonical name"),
                         dict(op="project", edge_id="e2", field="s"))
