"""Tests for AI-native documentation files."""

import os
import unittest

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
RUNBOOK_PATH = os.path.join(DOCS_DIR, "AI_NATIVE_RUNBOOK.md")
ARCHITECTURE_PATH = os.path.join(DOCS_DIR, "AI_NATIVE_ARCHITECTURE_V0.md")

REQUIRED_RUNBOOK_SECTIONS = [
    "VM Setup",
    "Environment Configuration",
    "Running the Daemon",
    "Stage Runners",
    "Verifier Commands",
    "Demos",
    "Troubleshooting",
    "Testing",
]

REQUIRED_ARCHITECTURE_SECTIONS = [
    "Primitives",
    "Module Map",
    "Data Flow",
]

REQUIRED_COMMAND_SNIPPETS = [
    "python -m src.agent_environment_lab.ai_native.cli",
    "python -m src.agent_environment_lab.ai_native.daemon",
    "curl http://localhost:8765/health",
]

REQUIRED_PRIMITIVES = [
    "IntentCell",
    "StateCapsule",
    "CapabilityWallet",
    "AgentPort",
    "Contract",
    "InstrumentRegistry",
    "ShadowWorld",
    "AffordanceMiner",
    "CausalLedger",
    "NamespaceCatalog",
    "AIDaemon",
    "InstrumentForge",
    "AgentMarket",
    "ReputationLedger",
    "VerifierMesh",
    "ConstraintField",
    "CommitProtocol",
    "AuthorityAudit",
    "Supervisor",
    "PeerDiscovery",
    "MeshRouter",
    "AttentionScheduler",
    "EscrowLedger",
    "DisputeResolver",
    "MarketClearingEngine",
    "CostModel",
    "OldworldFilesystem",
    "OldworldGit",
    "DeviceBus",
    "CommandSandbox",
    "EvalHarness",
    "InstrumentEvolution",
    "CapabilityGraph",
    "CausalMemoryMiner",
]


def read_file(path):
    """Read file content, return empty string if not found."""
    if not os.path.exists(path):
        return ""
    with open(path, "r") as f:
        return f.read()


class TestRunbookSections(unittest.TestCase):
    """Test that runbook contains required sections."""

    def setUp(self):
        self.content = read_file(RUNBOOK_PATH)

    def test_runbook_exists(self):
        self.assertTrue(os.path.exists(RUNBOOK_PATH),
                        f"Runbook not found at {RUNBOOK_PATH}")

    def test_runbook_required_sections(self):
        for section in REQUIRED_RUNBOOK_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, self.content,
                              f"Missing section: {section}")

    def test_runbook_command_snippets(self):
        for snippet in REQUIRED_COMMAND_SNIPPETS:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, self.content,
                              f"Missing command snippet: {snippet}")

    def test_runbook_env_example(self):
        self.assertIn("AI_NATIVE_LOG_LEVEL", self.content,
                      "Missing AI_NATIVE_LOG_LEVEL in .env example")
        self.assertIn("AI_NATIVE_DAEMON_PORT", self.content,
                      "Missing AI_NATIVE_DAEMON_PORT in .env example")

    def test_runbook_demo_sections(self):
        self.assertIn("Demo 1", self.content,
                      "Missing Demo 1 section")
        self.assertIn("Demo 2", self.content,
                      "Missing Demo 2 section")
        self.assertIn("Demo 3", self.content,
                      "Missing Demo 3 section")


class TestArchitectureSections(unittest.TestCase):
    """Test that architecture doc contains required sections."""

    def setUp(self):
        self.content = read_file(ARCHITECTURE_PATH)

    def test_architecture_exists(self):
        self.assertTrue(os.path.exists(ARCHITECTURE_PATH),
                        f"Architecture doc not found at {ARCHITECTURE_PATH}")

    def test_architecture_required_sections(self):
        for section in REQUIRED_ARCHITECTURE_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, self.content,
                              f"Missing section: {section}")

    def test_architecture_all_primitives(self):
        for primitive in REQUIRED_PRIMITIVES:
            with self.subTest(primitive=primitive):
                self.assertIn(primitive, self.content,
                              f"Missing primitive: {primitive}")

    def test_architecture_module_map(self):
        self.assertIn("src/agent_environment_lab/ai_native/", self.content,
                      "Missing module map path")
        self.assertIn("__init__.py", self.content,
                      "Missing __init__.py in module map")

    def test_architecture_data_flow_steps(self):
        self.assertIn("1.", self.content,
                      "Missing numbered data flow steps")
        self.assertIn("10.", self.content,
                      "Missing step 10 in data flow")


class TestDocConsistency(unittest.TestCase):
    """Test consistency between runbook and architecture doc."""

    def test_shared_primitives(self):
        runbook = read_file(RUNBOOK_PATH)
        architecture = read_file(ARCHITECTURE_PATH)
        for primitive in REQUIRED_PRIMITIVES[:5]:  # Check first 5
            with self.subTest(primitive=primitive):
                self.assertIn(primitive, runbook,
                              f"Primitive {primitive} missing from runbook")
                self.assertIn(primitive, architecture,
                              f"Primitive {primitive} missing from architecture")


if __name__ == "__main__":
    unittest.main()
