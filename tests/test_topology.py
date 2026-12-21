"""Source fidelity, passive interval geometry and endpoint-aligned windows."""
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bi_layer_agent.bi_layer_env import render_state
from bi_layer_agent.bi_layer_graph import BiLayerEvidenceGraph
from bi_layer_agent.datasets import load_facts
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import parse_action
from bi_layer_agent.schema import NEG_INF, POS_INF, parse_condition, parse_span
from tests.test_graph import bind_edge, seed


class SurfaceFidelity(unittest.TestCase):
    def test_raw_fields_survive_loading_retrieval_binding_and_rendering(self):
        start, end = " Beginning of Time ", "end of time"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "kg.csv"
            path.write_text("id,subject,predicate,object,start_time,end_time\n"
                            f'1,A,r,B,"{start}",{end}\n', encoding="utf-8")
            fact, = load_facts(path)
        span = fact.span
        self.assertEqual((span.ts, span.te), (NEG_INF, POS_INF))
        self.assertEqual((span.raw_ts, span.raw_te), (start, end))
        with self.assertRaises(FrozenInstanceError):
            span.raw_te = "+inf"
        self.assertTrue(parse_condition("te <= end of time")(span))
        self.assertTrue(parse_condition("ts >= beginning of time")(span))
        self.assertTrue(parse_condition("overlap [beginning of time, end of time]")(span))
        graph = BiLayerEvidenceGraph.from_init("When?", {
            "edges": [{"id": "e", "s": "A", "r": "r", "o": "B"}], "target": "?time"})
        evidence = HybridEngine([fact]).retrieve(graph, {"edge_id": "e", "mode": "probe_pair"})
        updated = graph.evolve([{"op": "bind_group", "edge_id": "e", "group_id": "g1"}])
        self.assertIs(updated.timeline()[0][-1], span)
        class Tokenizer:
            def encode(self, text, **kwargs):
                return text.split()
        for text in ("\n".join(evidence), render_state(updated, Tokenizer())):
            self.assertIn(f"[{start}..{end}]", text)
            self.assertNotIn("-inf", text)
            self.assertNotIn("+inf", text)

    def test_derived_bounds_keep_the_contributing_labels(self):
        graph = seed()
        bind_edge(graph, "e1", parse_span("beginning of time", "+2001-00-00T00:00:00Z"))
        bind_edge(graph, "e2", parse_span(" 1999-1-2 ", "end of time"))
        topology = graph.compute_topology()
        self.assertEqual(str(topology.common.spans[0]), "[ 1999-1-2 ..+2001-00-00T00:00:00Z]")
        self.assertEqual(str(topology.components[0]), "[beginning of time..end of time]")
        self.assertEqual(str(parse_span("-inf", "+inf")), "[-inf..+inf]")


class IntervalTopology(unittest.TestCase):
    def test_positive_measure_point_contact_and_gap(self):
        graph = seed([{"id": "joint", "type": "OVERLAP", "group": ["e1", "e2"]}])
        self.assertEqual(graph.describe_topology(), "")
        bind_edge(graph, "e1", parse_span("2000-02-27", "2000-02-29"))
        self.assertIn("pending", graph.describe_constraint("joint"))
        for start, relation, gaps in (("2000-02-28", "OVERLAP", []),
                                      ("2000-02-29", "MEETS", []),
                                      ("2000-03-02", "DISJOINT", [2])):
            with self.subTest(start=start):
                bind_edge(graph, "e2", parse_span(start, "2000-03-03"))
                result = graph.compute_topology()
                self.assertEqual(result.common.relation, relation)
                self.assertEqual(result.gaps, gaps)
                self.assertEqual(len(result.components), 1 + len(gaps))
                self.assertIn("common=" + relation, graph.describe_topology())
                self.assertIn(relation, graph.describe_constraint("joint"))
                if gaps:
                    self.assertIn("gap=2d", graph.describe_topology())
                else:
                    self.assertEqual(result.common.spans[0].dur_days, int(relation == "OVERLAP"))

    def test_connected_chain_with_empty_common_intersection(self):
        graph = seed()
        for key, start, end in (("e1", "2001-01-01", "2001-01-03"),
                                ("e2", "2001-01-03", "2001-01-07"),
                                ("e3", "2001-01-05", "2001-01-08")):
            bind_edge(graph, key, parse_span(start, end))
        geometry = graph.compute_topology()
        self.assertEqual(geometry.common.disjoint_days, 2)
        self.assertEqual(geometry.gaps, [])
        self.assertIn("union=CONNECTED components=1", graph.describe_topology())
        self.assertEqual(geometry.components, [parse_span("2001-01-01", "2001-01-08")])

    def test_repeated_occurrences_keep_holes_and_both_contact_types(self):
        graph = seed()
        bind_edge(graph, "e1", parse_span("2001-01-01", "2001-01-03"),
                  parse_span("2001-01-10", "2001-01-12"))
        bind_edge(graph, "e2", parse_span("2001-01-02", "2001-01-04"),
                  parse_span("2001-01-12", "2001-01-14"))
        self.assertEqual(graph.compute_topology(["e1"]).gaps, [7])
        self.assertEqual(graph.compute_topology().gaps, [6])
        self.assertEqual(graph.compute_topology().common.relation, "OVERLAP+MEETS")
        self.assertIn("union=DISCONNECTED components=2", graph.describe_topology())
        with self.assertRaises(ValueError):
            graph.compute_topology(["e1", "e3"])
        graph.timeline_enabled = False
        self.assertEqual(graph.describe_topology(), "")
        with self.assertRaises(ValueError):
            graph.compute_topology(["e1"])


class OffsetAlignment(unittest.TestCase):
    def graph(self, **fields):
        spec = {"id": "c", "type": "BEFORE", "target": "a", "ref": "b", "offset_days": 2}
        payload = {"edges": [{"id": k, "s": "A", "r": "r", "o": "?x"} for k in ("a", "b")],
                   "target": "?x", "constraints": [dict(spec, **fields)]}
        _, parsed = parse_action("<init_gq>" + json.dumps(payload) + "</init_gq>")
        return BiLayerEvidenceGraph.from_init("2 days or 1 year apart", parsed)

    def test_all_endpoint_pairs_both_directions(self):
        anchor = parse_span("2000-01-10", "2000-01-20")
        for direction, delta in (("BEFORE", -2), ("AFTER", 2)):
            for target in ("ts", "te"):
                for ref in ("ts", "te"):
                    with self.subTest(direction=direction, target=target, ref=ref):
                        graph = self.graph(type=direction, target_endpoint=target, ref_endpoint=ref)
                        bind_edge(graph, "b", anchor)
                        window = graph.compute_active_window("a")
                        day = f"2000-01-{(10 if ref == 'ts' else 20) + delta:02}"
                        # A matching start may extend past the anchor. A matching end
                        # may have started before it. Neither implies a whole-span gap.
                        span = (parse_span(day, "2020") if target == "ts" else parse_span("1900", day))
                        self.assertTrue(window.allows(span))
                        self.assertFalse(window.allows(anchor))
                        self.assertIn(f"{target} = {day}", window.describe())
                        self.assertIn(f"a.{target} vs b.{ref}", graph.describe_constraint("c"))

    def test_open_endpoint_ignored_only_if_selected_and_calendar_year_clipped(self):
        graph = self.graph(type="AFTER", target_endpoint="te", ref_endpoint="ts",
                           offset_days=None, offset_years=1)
        bind_edge(graph, "b", parse_span("2000-02-29", "end of time"),
                  parse_span("beginning of time", "2009"), parse_span("2002-03-04"))
        window = graph.compute_active_window("a")
        for end in ("2001-02-28", "2003-03-04"):
            self.assertTrue(window.allows(parse_span("1998", end)))
        self.assertFalse(window.allows(parse_span("1998", "2010-12-31")))

    def test_malformed_or_unused_endpoint_fails(self):
        with self.assertRaisesRegex(ValueError, "target_endpoint"):
            self.graph(target_endpoint="start")
        with self.assertRaisesRegex(ValueError, "requires offset"):
            self.graph(offset_days=None, ref_endpoint="ts")

    def test_joint_offsets_must_name_one_reference_occurrence(self):
        graph = self.graph(type="AFTER", target_endpoint="ts", ref_endpoint="ts")
        bind_edge(graph, "b", parse_span("2000-01-01", "2000-01-10"),
                  parse_span("2000-02-01", "2000-02-10"))
        graph.evidence_cache["a"] = {}
        _, action = parse_action('<evolve>{"ops":[{"op":"update_constraint","id":"c2",'
                                 '"type":"BEFORE","target":"a","ref":"b","target_endpoint":"te",'
                                 '"ref_endpoint":"te","offset_days":2}]}</evolve>')
        updated = graph.evolve(action["ops"])
        window = updated.compute_active_window("a")
        self.assertTrue(window.allows(parse_span("2000-01-03", "2000-01-08")))
        self.assertTrue(window.allows(parse_span("2000-02-03", "2000-02-08")))
        self.assertFalse(window.allows(parse_span("2000-01-03", "2000-02-08")))
        self.assertIn("paired", window.describe())
