import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from bi_layer_agent.bi_layer_graph import BiLayerEvidenceGraph
from bi_layer_agent.datasets import load_facts
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import ProtocolError, parse_action
from bi_layer_agent.schema import (
    NEG_INF, POS_INF, FoldedTripleBinding, TemporalFact, format_day, ordinal_day, parse_condition,
    parse_span,
)


class GregorianTests(unittest.TestCase):
    def test_round_trip(self):
        for year in (1, 4, 100, 400, 440, 1676, 1900, 2000, 9999):
            for month, day in ((1, 1), (2, 28), (3, 1), (12, 31)):
                n = ordinal_day(year, month, day)
                self.assertEqual(n, date(year, month, day).toordinal())
                self.assertEqual(format_day(n), date(year, month, day).isoformat())
        for raw in ("-0044-03-15", "0000-02-29", "-0400-02-29", "12000-01-01"):
            self.assertEqual(format_day(parse_span(raw).ts), raw)

    def test_precision_and_open_dates(self):
        self.assertEqual(parse_span("0440").dur_days, 365)
        self.assertEqual(parse_span("-0044-02").dur_days, 28)
        self.assertEqual(parse_span("1900-02").dur_days, 27)
        self.assertEqual(parse_span("2000-02-29").dur_days, 0)
        self.assertEqual(parse_span("-inf", "+inf").ts, NEG_INF)
        self.assertEqual(parse_span("-inf", "+inf").te, POS_INF)
        for args in (("1900-02-29",), ("2001", "2000"), ("no-date",)):
            with self.assertRaises(ValueError):
                parse_span(*args)

    def test_filter_granularity(self):
        self.assertTrue(parse_condition("te <= 2015-05")(parse_span("2015-05-31")))
        self.assertFalse(parse_condition("ts > 2015-05")(parse_span("2015-05-31")))
        self.assertTrue(parse_condition("overlap [-0044, 0000]")(parse_span("-0045", "-0044")))
        self.assertFalse(parse_condition("te < 2001")(parse_span("2001-01-01")))

    def test_unknown_trailing_fields(self):
        for raw, precision in (("-0044-00-00", "-0044"), ("440-00", "0440"),
                               ("+2000-02-00T00:00:00Z", "2000-02"),
                               ("1900-02-00", "1900-02")):
            span, expected = parse_span(raw), parse_span(precision)
            self.assertEqual((span.ts, span.te), (expected.ts, expected.te))
            self.assertEqual((span.raw_ts, span.raw_te), (raw, raw))
        self.assertTrue(parse_condition("te <= 2000-02-00")(parse_span("2000-02-29")))
        self.assertFalse(parse_condition("ts > -0044-00-00")(parse_span("-0044-12-31")))
        for raw in ("2000-00-15", "2000-13-00", "1900-02-29", "2000-01-01T12:00:00Z"):
            with self.assertRaises(ValueError):
                parse_span(raw)

    def test_quarantine_does_not_reorder_or_invent_facts(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "cron.csv"
            source.write_text(
                "id,subject,predicate,object,start_time,end_time\n"
                "1,A,r,B,-0044-00-00,-0044-02-00\n"
                "2,A,r,B,1925-01-01,1920-01-01\n"
                "3,A,r,,1823-01-01,1826-01-01\n"
                "4,A,r,B,1900-02-29,1901\n"
                "5,A,r,B,440-01-01,0440-12-31\n", encoding="utf-8")
            rejected = {}
            facts = list(load_facts(source, rejected=rejected))
        self.assertEqual([f.fact_id for f in facts], [1, 5])
        self.assertEqual(format_day(facts[0].span.te), "-0044-02-29")
        self.assertEqual(rejected, {"reversed": ["2"], "missing_endpoint": ["3"],
                                    "invalid_date": ["4"]})


def seed(constraints=None):
    return BiLayerEvidenceGraph.from_init("question", {
        "target": "?x",
        "edges": [{"id": f"e{i}", "s": "A", "r": "r", "o": "?x"} for i in (1, 2, 3)],
        "constraints": constraints or [],
    })


def bind_edge(graph, key, *spans):
    edge = graph.edges[key]
    edge.status = "BOUND"
    edge.bindings = [FoldedTripleBinding("A", "r", "X", list(spans))]


class ProjectionTests(unittest.TestCase):
    def test_fixed_day_gap_filters_the_end_of_a_whole_term(self):
        graph = BiLayerEvidenceGraph.from_init("Who held the post 5844 days before the nomination?", {
            "target": "?who", "edges": [
                {"id": "e1", "s": "Candidate", "r": "nominated", "o": "Prize"},
                {"id": "e2", "s": "?who", "r": "held", "o": "Post"}],
            "constraints": [{"id": "c", "type": "BEFORE", "target": "e2", "ref": "e1",
                             "offset_days": 5844}]})
        self.assertEqual(graph.compute_active_window("e2").describe(), "all dates")
        bind_edge(graph, "e1", parse_span("2004-01-01", "2005-01-01"))
        self.assertIn("te = 1988-01-01", graph.describe_constraint("c"))
        engine = HybridEngine([
            TemporalFact(i, name, "held", "Post", parse_span("1979-01-01", end))
            for i, (name, end) in enumerate([("early", "1987-12-31"), ("match", "1988-01-01"),
                                               ("late", "1988-01-02")])])
        engine.retrieve(graph, {"edge_id": "e2", "mode": "probe_entity"})
        group = graph.evidence_cache["e2"]["g1"]
        self.assertEqual([f.subj for f in group], ["match"])

    def test_offsets_on_repeated_and_open_references(self):
        g = seed()
        g.question = "What happened 3 days after the event?"
        _, edit = parse_action('<evolve>{"ops":[{"op":"update_constraint","id":"c",'
                               '"type":"AFTER","target":"e2","ref":"e1","offset_days":3}]}</evolve>')
        g.evidence_cache["e1"] = {}
        g = g.evolve(edit["ops"])
        bind_edge(g, "e1", parse_span("1999", "2000-02-26"), parse_span("2000-03-01"))
        w = g.compute_active_window("e2")
        self.assertTrue(w.allows(parse_span("2000-02-29", "2002")))
        self.assertTrue(w.allows(parse_span("2000-03-04")))
        self.assertFalse(w.allows(parse_span("2000-03-01", "2001")))
        bind_edge(g, "e1", parse_span("1999", "+inf"))
        self.assertEqual(g.compute_active_window("e2").describe(), "EMPTY")

    def test_calendar_year_gap_and_field_errors(self):
        c = {"id": "c", "type": "AFTER", "target": "e2", "ref": "e1", "offset_years": 1}
        def make(**overrides):
            p = {"target": "?v", "edges": [{"id": k, "s": "A", "r": "r", "o": "?v"}
                                           for k in ("e1", "e2")],
                 "constraints": [dict(c, **overrides)]}
            _, parsed = parse_action("<init_gq>" + json.dumps(p) + "</init_gq>")
            return BiLayerEvidenceGraph.from_init("Who appeared 1 year after the event?", parsed)
        g = make()
        bind_edge(g, "e1", parse_span("0000-02-29"), parse_span("-0002-06-01"))
        window = g.compute_active_window("e2")
        self.assertTrue(window.allows(parse_span("0001-02-28")))
        self.assertTrue(window.allows(parse_span("-0001-06-01")))
        with self.assertRaisesRegex(ProtocolError, r"constraints\[0\].*offset_weeks"):
            make(offset_weeks=1)
        for bad in (True, 1.5, 0, -1, "1"):
            with self.assertRaisesRegex(ValueError, "offset_years"):
                make(offset_years=bad)
        with self.assertRaisesRegex(ValueError, "no matching quantity"):
            make(offset_years=21)
        with self.assertRaisesRegex(ValueError, "only one"):
            make(offset_days=365)
        with self.assertRaisesRegex(ValueError, "BEFORE or AFTER"):
            make(type="OVERLAP")

    def test_before_after(self):
        for side in ("BEFORE", "AFTER"):
            for mode in ("strict", "relaxed"):
                graph = seed([{"id": "c1", "type": side, "target": "e2", "ref": "e1",
                               "mode": mode}])
                bind_edge(graph, "e1", parse_span("2001", "2002"), parse_span("2004"))
                window = graph.compute_active_window("e2")
                self.assertEqual(window.allows(parse_span("2002")), mode == "relaxed")
                self.assertEqual(window.allows(parse_span("1999")), side == "BEFORE")
                self.assertEqual(window.allows(parse_span("2005")), side == "AFTER")

    def test_immediate_boundary(self):
        for side, raw in (("BEFORE", "1945-07-26"), ("AFTER", "1951-10-26")):
            g = seed([{"id": "c1", "type": "IMMEDIATELY_" + side, "target": "e2", "ref": "e1"}])
            bind_edge(g, "e1", parse_span("1945-07-26", "1951-10-26"))
            interval = parse_span(raw)
            self.assertFalse(g.compute_active_window("e2").allows(interval))
            g.constraints["c1"].mode = "relaxed"
            win = g.compute_active_window("e2")
            self.assertTrue(win.allows(interval))
            self.assertEqual(win.gap(interval), 0)

    def test_disconnected_occurrences_do_not_fill_gaps(self):
        graph = seed([{"id": "c1", "type": "OVERLAP", "group": ["e1", "e2", "e3"]}])
        bind_edge(graph, "e1", parse_span("2001"), parse_span("2003"))
        bind_edge(graph, "e2", parse_span("2001-11", "2003-02"))
        self.assertEqual(len(graph.compute_group_overlap(["e1", "e2"]).spans), 2)
        win = graph.compute_active_window("e3")
        self.assertTrue(win.allows(parse_span("2001-12")))
        self.assertFalse(win.allows(parse_span("2002")))
        bind_edge(graph, "e3", parse_span("2002"))
        common = graph.compute_group_overlap(["e1", "e2", "e3"])
        self.assertEqual(common.disjoint_days, 1)
        self.assertIn("EMPTY", graph.describe_constraint("c1"))

    def test_conflicting_constraints(self):
        graph = seed([{"id": "c1", "type": "EXPLICIT_WINDOW", "target": "e2", "t_min": "2005"},
                      {"id": "c2", "type": "BEFORE", "target": "e2", "ref": "e1"}])
        bind_edge(graph, "e1", parse_span("2001"))
        self.assertFalse(graph.compute_active_window("e2").allows(parse_span("1990", "2010")))
        graph.timeline_enabled = False
        self.assertTrue(graph.compute_active_window("e2").allows(parse_span("2010")))
        self.assertEqual(graph.timeline(), [])


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = HybridEngine([
            TemporalFact(i, "A", "r", f"X{i%4}", parse_span(f"2001-01-{i:02}"))
            for i in range(20, 0, -1)
        ] + [TemporalFact(21, "A", "other", "Y", parse_span("2000")),
             TemporalFact(22, "Stellenbosch_University", "r", "South_Africa", parse_span("0440"))])

    def test_pair_direction_and_connectivity(self):
        g = seed()
        g.edges["e1"].subj = "South Africa"
        g.edges["e1"].obj = "University of Stellenbosch"
        lines = self.engine.retrieve(g, {"edge_id": "e1", "mode": "probe_pair"})
        self.assertIn("In:", " ".join(lines))
        self.assertEqual(len(g.evidence_cache["e1"]), 1)
        g = g.evolve([{"op": "bind_group", "edge_id": "e1", "group_id": "g1"}])
        self.assertEqual(g.edges["e1"].subj, "Stellenbosch_University")

    def test_complete_binding_and_rollback(self):
        g = seed()
        self.engine.retrieve(g, {"edge_id": "e1", "mode": "probe_entity"})
        op = {"op": "bind_group", "edge_id": "e1", "group_id": "g1"}
        with self.assertRaises(ValueError):
            g.evolve([op, dict(op, edge_id="e2")])
        self.assertEqual(g.step, 0)
        self.assertEqual(g.edges["e1"].bindings, [])
        new = g.evolve([op])
        self.assertEqual(len(new.edges["e1"].bindings), 4)
        self.assertEqual(len(new.timeline()), 20)
        self.assertEqual(new.timeline()[0][-1].raw_ts, "2001-01-01")
        self.assertFalse(new.evidence_cache)
        with self.assertRaises(ValueError):
            new.evolve([op])

    def test_slice_all_is_not_top_k(self):
        g = seed()
        self.engine.retrieve(g, {"edge_id": "e1", "mode": "probe_entity"})
        self.engine.retrieve(g, {"edge_id": "e1", "mode": "slice_timeline", "group_id": "g1",
                                 "order": "te_desc", "limit": 60, "t_cond": "ts > 2001-01-02"})
        cache = g.evidence_cache["e1"]
        self.assertEqual(len(cache), 16)
        self.assertEqual(cache["c1"][0].fact_id, 20)
        self.assertEqual(len(g.evolve([{"op": "bind_slice_all", "edge_id": "e1"}]).timeline()), 18)
        one = g.evolve([{"op": "bind_cands", "edge_id": "e1", "cand_ids": ["c1"]}])
        self.assertEqual(one.timeline()[0][-1].raw_te, "2001-01-20")

    def test_boundary_and_pruning(self):
        graph = seed([{"id": "w", "type": "EXPLICIT_WINDOW", "target": "e1",
                       "t_min": "2001-01-14"}])
        lines = self.engine.retrieve(graph, {"edge_id": "e1", "mode": "probe_entity"})
        self.assertIn("Boundary note", " ".join(lines))
        graph = graph.evolve([
            {"op": "bind_group", "edge_id": "e1", "group_id": "g1", "t_cond": "te <= 2001-01-18"},
            {"op": "prune_entities", "edge_id": "e1", "keep": ["X2"]},
            {"op": "drop_edge", "edge_id": "e2"},
            {"op": "add_edge", "id": "e4", "s": "B", "r": "r", "o": "?other"},
        ])
        self.assertEqual(graph.edges["e2"].status, "PRUNED")
        self.assertEqual([s.raw_te for *_, s in graph.timeline()], ["2001-01-14", "2001-01-18"])


if __name__ == "__main__":
    unittest.main()
