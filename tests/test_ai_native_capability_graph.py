"""
Tests for the capability graph module.
"""

import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.capability_graph import (
    CapabilityNode,
    CapabilityEdge,
    CapabilityGraph,
    EDGE_TYPES,
)


class TestCapabilityNode(unittest.TestCase):
    def test_valid_node(self):
        node = CapabilityNode("n1", "Test Node", "capability")
        self.assertEqual(node.node_id, "n1")
        self.assertEqual(node.label, "Test Node")
        self.assertEqual(node.node_type, "capability")
        self.assertEqual(node.metadata, "")

    def test_invalid_empty_id(self):
        with self.assertRaises(ValueError):
            CapabilityNode("", "label", "type")

    def test_invalid_empty_label(self):
        with self.assertRaises(ValueError):
            CapabilityNode("id", "", "type")

    def test_invalid_empty_type(self):
        with self.assertRaises(ValueError):
            CapabilityNode("id", "label", "")

    def test_metadata(self):
        node = CapabilityNode("n1", "Test", "agent", metadata='{"key": "val"}')
        self.assertEqual(node.metadata, '{"key": "val"}')


class TestCapabilityEdge(unittest.TestCase):
    def test_valid_edge(self):
        edge = CapabilityEdge("src", "tgt", "uses")
        self.assertEqual(edge.source_id, "src")
        self.assertEqual(edge.target_id, "tgt")
        self.assertEqual(edge.edge_type, "uses")
        self.assertEqual(edge.weight, 1.0)
        self.assertEqual(edge.metadata, "")

    def test_invalid_empty_source(self):
        with self.assertRaises(ValueError):
            CapabilityEdge("", "tgt", "uses")

    def test_invalid_empty_target(self):
        with self.assertRaises(ValueError):
            CapabilityEdge("src", "", "uses")

    def test_invalid_edge_type(self):
        with self.assertRaises(ValueError):
            CapabilityEdge("src", "tgt", "invalid_type")

    def test_valid_all_edge_types(self):
        for et in EDGE_TYPES:
            edge = CapabilityEdge("src", "tgt", et)
            self.assertEqual(edge.edge_type, et)

    def test_negative_weight(self):
        with self.assertRaises(ValueError):
            CapabilityEdge("src", "tgt", "uses", weight=-1.0)

    def test_custom_weight_and_metadata(self):
        edge = CapabilityEdge("src", "tgt", "paid", weight=0.5, metadata="test")
        self.assertEqual(edge.weight, 0.5)
        self.assertEqual(edge.metadata, "test")


class TestCapabilityGraphInMemory(unittest.TestCase):
    def setUp(self):
        self.graph = CapabilityGraph(":memory:")

    def tearDown(self):
        self.graph.close()

    def test_add_and_get_node(self):
        node = CapabilityNode("n1", "Node 1", "capability")
        self.graph.add_node(node)
        retrieved = self.graph.get_node("n1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.node_id, "n1")
        self.assertEqual(retrieved.label, "Node 1")
        self.assertEqual(retrieved.node_type, "capability")

    def test_get_nonexistent_node(self):
        self.assertIsNone(self.graph.get_node("nonexistent"))

    def test_add_edge(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        edge = CapabilityEdge("a", "b", "uses")
        self.graph.add_edge(edge)
        retrieved = self.graph.get_edge("a", "b", "uses")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.source_id, "a")
        self.assertEqual(retrieved.target_id, "b")
        self.assertEqual(retrieved.edge_type, "uses")

    def test_add_edge_missing_source(self):
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        with self.assertRaises(ValueError):
            self.graph.add_edge(CapabilityEdge("a", "b", "uses"))

    def test_add_edge_missing_target(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        with self.assertRaises(ValueError):
            self.graph.add_edge(CapabilityEdge("a", "b", "uses"))

    def test_neighbors(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "C", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.add_edge(CapabilityEdge("a", "c", "verifies"))
        neighbors = self.graph.neighbors("a")
        self.assertEqual(len(neighbors), 2)
        targets = {n[0] for n in neighbors}
        self.assertIn("b", targets)
        self.assertIn("c", targets)

    def test_neighbors_filtered(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "C", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.add_edge(CapabilityEdge("a", "c", "verifies"))
        neighbors = self.graph.neighbors("a", edge_type="uses")
        self.assertEqual(len(neighbors), 1)
        self.assertEqual(neighbors[0][0], "b")

    def test_path_exists_direct(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.assertTrue(self.graph.path_exists("a", "b"))

    def test_path_exists_indirect(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "C", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.add_edge(CapabilityEdge("b", "c", "verifies"))
        self.assertTrue(self.graph.path_exists("a", "c"))

    def test_path_exists_none(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.assertFalse(self.graph.path_exists("a", "b"))

    def test_path_exists_same_node(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.assertTrue(self.graph.path_exists("a", "a"))

    def test_shortest_path_direct(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        path = self.graph.shortest_path("a", "b")
        self.assertEqual(path, ["a", "b"])

    def test_shortest_path_indirect(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "C", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.add_edge(CapabilityEdge("b", "c", "verifies"))
        path = self.graph.shortest_path("a", "c")
        self.assertEqual(path, ["a", "b", "c"])

    def test_shortest_path_none(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        path = self.graph.shortest_path("a", "b")
        self.assertIsNone(path)

    def test_shortest_path_same_node(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        path = self.graph.shortest_path("a", "a")
        self.assertEqual(path, ["a"])

    def test_rank_by_success_empty(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        rankings = self.graph.rank_by_success("a")
        self.assertEqual(len(rankings), 1)
        self.assertEqual(rankings[0][0], "a")
        self.assertEqual(rankings[0][1], 0.0)

    def test_rank_by_success(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "C", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "verifies"))
        self.graph.add_edge(CapabilityEdge("a", "c", "failed"))
        rankings = self.graph.rank_by_success("a")
        # a has 1 verifies, 1 failed => 0.5; b has 0 verifies, 0 failed => 0.0; c has 0 verifies, 0 failed => 0.0
        # a should be first, then b and c in alphabetical order
        self.assertEqual(len(rankings), 3)
        self.assertEqual(rankings[0][0], "a")
        self.assertAlmostEqual(rankings[0][1], 0.5)
        # b and c both 0.0, sorted by node_id
        self.assertEqual(rankings[1][0], "b")
        self.assertEqual(rankings[2][0], "c")

    def test_rank_by_success_multiple_edges(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_edge(CapabilityEdge("a", "b", "verifies"))
        self.graph.add_edge(CapabilityEdge("a", "b", "verifies"))  # duplicate replaced
        self.graph.add_edge(CapabilityEdge("a", "b", "failed"))
        rankings = self.graph.rank_by_success("a")
        # a has 1 verifies, 1 failed => 0.5; b has 0 verifies, 0 failed => 0.0
        self.assertEqual(len(rankings), 2)
        self.assertEqual(rankings[0][0], "a")
        self.assertAlmostEqual(rankings[0][1], 0.5)

    def test_all_nodes(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        nodes = self.graph.all_nodes()
        self.assertEqual(len(nodes), 2)
        ids = {n.node_id for n in nodes}
        self.assertIn("a", ids)
        self.assertIn("b", ids)

    def test_all_edges(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        edges = self.graph.all_edges()
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0].source_id, "a")
        self.assertEqual(edges[0].target_id, "b")

    def test_clear(self):
        self.graph.add_node(CapabilityNode("a", "A", "agent"))
        self.graph.add_node(CapabilityNode("b", "B", "instrument"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.clear()
        self.assertEqual(len(self.graph.all_nodes()), 0)
        self.assertEqual(len(self.graph.all_edges()), 0)


class TestCapabilityGraphPersistence(unittest.TestCase):
    def test_persistence(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            # Create graph and add data
            graph = CapabilityGraph(db_path)
            graph.add_node(CapabilityNode("n1", "Node 1", "capability"))
            graph.add_node(CapabilityNode("n2", "Node 2", "instrument"))
            graph.add_edge(CapabilityEdge("n1", "n2", "uses"))
            graph.close()

            # Reopen and verify
            graph2 = CapabilityGraph(db_path)
            self.assertIsNotNone(graph2.get_node("n1"))
            self.assertIsNotNone(graph2.get_node("n2"))
            self.assertIsNotNone(graph2.get_edge("n1", "n2", "uses"))
            self.assertTrue(graph2.path_exists("n1", "n2"))
            graph2.close()
        finally:
            os.unlink(db_path)

    def test_multiple_graphs_independent(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f1, \
             tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f2:
            db1 = f1.name
            db2 = f2.name
        try:
            g1 = CapabilityGraph(db1)
            g1.add_node(CapabilityNode("x", "X", "agent"))
            g1.close()

            g2 = CapabilityGraph(db2)
            g2.add_node(CapabilityNode("y", "Y", "instrument"))
            g2.close()

            g1r = CapabilityGraph(db1)
            self.assertIsNotNone(g1r.get_node("x"))
            self.assertIsNone(g1r.get_node("y"))
            g1r.close()

            g2r = CapabilityGraph(db2)
            self.assertIsNotNone(g2r.get_node("y"))
            self.assertIsNone(g2r.get_node("x"))
            g2r.close()
        finally:
            os.unlink(db1)
            os.unlink(db2)


class TestCapabilityGraphComplexPaths(unittest.TestCase):
    def setUp(self):
        self.graph = CapabilityGraph(":memory:")
        # Build a small graph:
        # a -> b -> d
        # a -> c -> d
        # a -> e
        self.graph.add_node(CapabilityNode("a", "Agent A", "agent"))
        self.graph.add_node(CapabilityNode("b", "Instrument B", "instrument"))
        self.graph.add_node(CapabilityNode("c", "Instrument C", "instrument"))
        self.graph.add_node(CapabilityNode("d", "Outcome D", "outcome"))
        self.graph.add_node(CapabilityNode("e", "Outcome E", "outcome"))
        self.graph.add_edge(CapabilityEdge("a", "b", "uses"))
        self.graph.add_edge(CapabilityEdge("a", "c", "uses"))
        self.graph.add_edge(CapabilityEdge("b", "d", "verifies"))
        self.graph.add_edge(CapabilityEdge("c", "d", "verifies"))
        self.graph.add_edge(CapabilityEdge("a", "e", "verifies"))

    def tearDown(self):
        self.graph.close()

    def test_path_exists_complex(self):
        self.assertTrue(self.graph.path_exists("a", "d"))
        self.assertTrue(self.graph.path_exists("a", "e"))
        self.assertFalse(self.graph.path_exists("b", "a"))

    def test_shortest_path_multiple(self):
        path = self.graph.shortest_path("a", "d")
        # Both a->b->d and a->c->d are length 3; BFS returns the first found
        self.assertEqual(len(path), 3)
        self.assertEqual(path[0], "a")
        self.assertEqual(path[-1], "d")

    def test_rank_by_success_complex(self):
        # a has 1 verifies (to e) and 0 failed => 1.0
        # b has 1 verifies (to d) and 0 failed => 1.0
        # c has 1 verifies (to d) and 0 failed => 1.0
        # d has 0 verifies, 0 failed => 0.0
        # e has 0 verifies, 0 failed => 0.0
        rankings = self.graph.rank_by_success("a")
        # a, b, c should have 1.0; d, e 0.0
        self.assertEqual(len(rankings), 5)
        self.assertAlmostEqual(rankings[0][1], 1.0)
        self.assertAlmostEqual(rankings[1][1], 1.0)
        self.assertAlmostEqual(rankings[2][1], 1.0)
        self.assertAlmostEqual(rankings[3][1], 0.0)
        self.assertAlmostEqual(rankings[4][1], 0.0)


if __name__ == "__main__":
    unittest.main()
