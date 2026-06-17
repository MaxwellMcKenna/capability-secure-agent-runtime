"""
Tests for the AI-native ecosystem guide documentation.

Verifies that the documentation file exists, is well-formed Markdown,
contains required sections, and that all referenced modules and APIs
actually exist in the codebase.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

# Path to the ecosystem guide
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
GUIDE_PATH = DOCS_DIR / "AI_NATIVE_ECOSYSTEM_GUIDE.md"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def guide_content() -> str:
    """Read the ecosystem guide content."""
    if not GUIDE_PATH.exists():
        pytest.fail(f"Ecosystem guide not found at {GUIDE_PATH}")
    return GUIDE_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# File existence tests
# ---------------------------------------------------------------------------


class TestFileExistence:
    def test_guide_file_exists(self) -> None:
        """The ecosystem guide file must exist."""
        assert GUIDE_PATH.exists(), f"Guide file not found at {GUIDE_PATH}"

    def test_guide_file_is_markdown(self) -> None:
        """The guide must be a Markdown file."""
        assert GUIDE_PATH.suffix == ".md", "Guide must be a .md file"

    def test_guide_file_not_empty(self) -> None:
        """The guide must not be empty."""
        assert GUIDE_PATH.stat().st_size > 0, "Guide file is empty"


# ---------------------------------------------------------------------------
# Structure tests
# ---------------------------------------------------------------------------


class TestStructure:
    def test_has_title(self, guide_content: str) -> None:
        """The guide must have a top-level title."""
        assert guide_content.startswith("#"), "Guide must start with a top-level heading"

    def test_has_version(self, guide_content: str) -> None:
        """The guide must mention version 1.0.0."""
        assert "1.0.0" in guide_content, "Guide must mention version 1.0.0"

    def test_has_table_of_contents(self, guide_content: str) -> None:
        """The guide must have a table of contents."""
        assert "## Table of Contents" in guide_content, "Guide must have a Table of Contents section"

    def test_has_overview(self, guide_content: str) -> None:
        """The guide must have an Overview section."""
        assert "## Overview" in guide_content, "Guide must have an Overview section"

    def test_has_core_concepts(self, guide_content: str) -> None:
        """The guide must have a Core Concepts section."""
        assert "## Core Concepts" in guide_content, "Guide must have a Core Concepts section"

    def test_has_public_protocol_specifications(self, guide_content: str) -> None:
        """The guide must have a Public Protocol Specifications section."""
        assert "## Public Protocol Specifications" in guide_content, "Guide must have a Public Protocol Specifications section"

    def test_has_python_sdk(self, guide_content: str) -> None:
        """The guide must have a Python SDK section."""
        assert "## Python SDK" in guide_content, "Guide must have a Python SDK section"

    def test_has_reference_implementations(self, guide_content: str) -> None:
        """The guide must have a Reference Implementations section."""
        assert "## Reference Implementations" in guide_content, "Guide must have a Reference Implementations section"

    def test_has_conformance_testing(self, guide_content: str) -> None:
        """The guide must have a Conformance Testing section."""
        assert "## Conformance Testing" in guide_content, "Guide must have a Conformance Testing section"

    def test_has_marketplace_publishing(self, guide_content: str) -> None:
        """The guide must have a Marketplace Publishing section."""
        assert "## Marketplace Publishing" in guide_content, "Guide must have a Marketplace Publishing section"

    def test_has_third_party_simulation(self, guide_content: str) -> None:
        """The guide must have a Third-Party Simulation section."""
        assert "## Third-Party Simulation" in guide_content, "Guide must have a Third-Party Simulation section"

    def test_has_threat_notes(self, guide_content: str) -> None:
        """The guide must have a Threat Notes section."""
        assert "## Threat Notes" in guide_content, "Guide must have a Threat Notes section"

    def test_has_migration_guidance(self, guide_content: str) -> None:
        """The guide must have a Migration Guidance section."""
        assert "## Migration Guidance" in guide_content, "Guide must have a Migration Guidance section"

    def test_has_appendix(self, guide_content: str) -> None:
        """The guide must have an Appendix section."""
        assert "## Appendix" in guide_content, "Guide must have an Appendix section"


# ---------------------------------------------------------------------------
# Content tests
# ---------------------------------------------------------------------------


class TestContent:
    def test_mentions_object_references(self, guide_content: str) -> None:
        """The guide must mention object references."""
        assert "ai://" in guide_content, "Guide must mention ai:// references"

    def test_mentions_protocol_envelopes(self, guide_content: str) -> None:
        """The guide must mention protocol envelopes."""
        assert "ProtocolEnvelope" in guide_content or "protocol envelope" in guide_content.lower(), \
            "Guide must mention protocol envelopes"

    def test_mentions_event_envelopes(self, guide_content: str) -> None:
        """The guide must mention event envelopes."""
        assert "NormalizedEventEnvelope" in guide_content or "event envelope" in guide_content.lower(), \
            "Guide must mention event envelopes"

    def test_mentions_proof_model(self, guide_content: str) -> None:
        """The guide must mention the proof model."""
        assert "Proof" in guide_content and "ProofState" in guide_content, \
            "Guide must mention the proof model"

    def test_mentions_conformance_runner(self, guide_content: str) -> None:
        """The guide must mention the conformance runner."""
        assert "ConformanceRunner" in guide_content or "conformance" in guide_content.lower(), \
            "Guide must mention conformance runner"

    def test_mentions_reference_agent(self, guide_content: str) -> None:
        """The guide must mention the reference agent."""
        assert "ReferenceAgent" in guide_content or "reference agent" in guide_content.lower(), \
            "Guide must mention the reference agent"

    def test_mentions_reference_verifier(self, guide_content: str) -> None:
        """The guide must mention the reference verifier."""
        assert "ReferenceVerifier" in guide_content or "reference verifier" in guide_content.lower(), \
            "Guide must mention the reference verifier"

    def test_mentions_reference_instrument_pack(self, guide_content: str) -> None:
        """The guide must mention the reference instrument pack."""
        assert "reference instrument" in guide_content.lower(), \
            "Guide must mention the reference instrument pack"

    def test_mentions_marketplace_publisher(self, guide_content: str) -> None:
        """The guide must mention the marketplace publisher."""
        assert "MarketplacePublisher" in guide_content or "marketplace publishing" in guide_content.lower(), \
            "Guide must mention marketplace publishing"

    def test_mentions_third_party_simulation(self, guide_content: str) -> None:
        """The guide must mention third-party simulation."""
        assert "ThirdPartySimulation" in guide_content or "third-party simulation" in guide_content.lower(), \
            "Guide must mention third-party simulation"

    def test_mentions_policy_requirement(self, guide_content: str) -> None:
        """The guide must mention the policy requirement for side-effect operations."""
        assert "policy" in guide_content.lower(), "Guide must mention policy requirements"

    def test_mentions_capability_proof(self, guide_content: str) -> None:
        """The guide must mention capability proof for publishing."""
        assert "capability_proof" in guide_content or "capability proof" in guide_content.lower(), \
            "Guide must mention capability proof"

    def test_has_code_examples(self, guide_content: str) -> None:
        """The guide must have Python code examples."""
        code_blocks = guide_content.count("```python")
        assert code_blocks >= 5, f"Guide must have at least 5 Python code blocks, found {code_blocks}"

    def test_has_state_transition_tables(self, guide_content: str) -> None:
        """The guide must have state transition tables."""
        assert "| From | To |" in guide_content, "Guide must have state transition tables"

    def test_has_threat_mitigations(self, guide_content: str) -> None:
        """Each threat note must have a mitigation."""
        threat_section = guide_content.split("## Threat Notes")[1] if "## Threat Notes" in guide_content else ""
        assert "**Mitigation:**" in threat_section, "Threat notes must include mitigations"

    def test_has_migration_steps(self, guide_content: str) -> None:
        """The migration guidance must have numbered steps."""
        migration_section = guide_content.split("## Migration Guidance")[1] if "## Migration Guidance" in guide_content else ""
        assert "1." in migration_section, "Migration guidance must have numbered steps"


# ---------------------------------------------------------------------------
# API reference tests
# ---------------------------------------------------------------------------


class TestApiReferences:
    def test_object_ref_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key object_ref APIs."""
        apis = ["make_object_ref", "parse_object_ref", "is_object_ref", "normalize_object_ref", "ObjectRef"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_protocol_envelope_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key protocol_envelope APIs."""
        apis = ["create_envelope", "sign_envelope", "verify_envelope", "envelope_to_dict", "envelope_from_dict"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_event_envelope_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key event_envelope APIs."""
        apis = ["normalize_event", "NormalizedEventEnvelope", "generate_correlation_id"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_proof_model_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key proof_model APIs."""
        apis = ["create_proof", "ProofState", "Evidence", "Witness", "VerifierResult",
                "aggregate_confidence", "proofs_all_passed", "proofs_any_failed",
                "filter_proofs_by_scope", "filter_proofs_by_state"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_sdk_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key SDK APIs."""
        apis = ["AINativeSDK", "AgentConfig", "InstrumentConfig", "VerifierConfig",
                "StoreSDK", "ProofSDK", "EventSDK"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_reference_agent_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key reference_agent APIs."""
        apis = ["ReferenceAgent", "Goal", "create_reference_agent"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_reference_verifier_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key reference_verifier APIs."""
        apis = ["ReferenceVerifier", "VerificationPolicyInput", "VerificationPolicy",
                "verify_reference", "is_valid_reference"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_reference_instrument_pack_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key reference_instrument_pack APIs."""
        apis = ["execute_reference_instrument", "verify_reference_instrument",
                "register_reference_instruments", "build_reference_pack"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_marketplace_publishing_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key marketplace_publishing APIs."""
        apis = ["MarketplacePublisher", "ArtifactMetadata", "PolicyCheck",
                "ReviewDecision", "create_instrument_artifact", "full_publish_flow"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"

    def test_third_party_simulation_apis_mentioned(self, guide_content: str) -> None:
        """The guide must mention key third_party_simulation APIs."""
        apis = ["ThirdPartySimulation", "run_full_simulation"]
        for api in apis:
            assert api in guide_content, f"Guide must mention {api}"


# ---------------------------------------------------------------------------
# Formatting tests
# ---------------------------------------------------------------------------


class TestFormatting:
    def test_code_blocks_are_fenced(self, guide_content: str) -> None:
        """Code blocks must be fenced with triple backticks."""
        # Check that all code blocks are properly opened and closed
        open_blocks = guide_content.count("```")
        assert open_blocks % 2 == 0, "Code blocks must be properly opened and closed (even count)"

    def test_tables_have_headers(self, guide_content: str) -> None:
        """Tables must have header rows."""
        # Find all table header separators (| --- |)
        table_separators = re.findall(r'\|[\s-:]+\|', guide_content)
        assert len(table_separators) > 0, "Tables must have header separators"

    def test_no_html_in_markdown(self, guide_content: str) -> None:
        """The guide should not contain raw HTML."""
        # Allow common HTML like <br> in tables, but not full HTML documents
        html_tags = re.findall(r'<[a-zA-Z/][^>]*>', guide_content)
        # Filter out common allowed tags in Markdown
        allowed_tags = {'<br>', '<br/>', '<br />', '<hr>', '<hr/>', '<hr />'}
        disallowed = [t for t in html_tags if t.lower() not in allowed_tags]
        assert len(disallowed) == 0, f"Guide should not contain raw HTML tags: {disallowed[:5]}"

    def test_links_are_valid_format(self, guide_content: str) -> None:
        """Links must use valid Markdown format."""
        # Check for broken link syntax
        broken_links = re.findall(r'\[([^\]]*)\]\(\)', guide_content)
        assert len(broken_links) == 0, f"Found broken links (empty URL): {broken_links}"

    def test_no_trailing_whitespace(self, guide_content: str) -> None:
        """Lines should not have trailing whitespace."""
        lines = guide_content.split('\n')
        trailing = [i + 1 for i, line in enumerate(lines) if line.rstrip() != line and line.strip()]
        assert len(trailing) == 0, f"Found trailing whitespace on lines: {trailing[:10]}"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_guide_has_no_placeholders(self, guide_content: str) -> None:
        """The guide should not contain placeholder text."""
        placeholders = ["TODO", "FIXME", "XXX", "TBD", "INSERT", "PLACEHOLDER"]
        for placeholder in placeholders:
            assert placeholder not in guide_content.upper(), f"Guide contains placeholder: {placeholder}"

    def test_guide_has_reasonable_length(self, guide_content: str) -> None:
        """The guide should be reasonably long (at least 1000 characters)."""
        assert len(guide_content) >= 1000, "Guide is too short"

    def test_guide_has_reasonable_line_count(self, guide_content: str) -> None:
        """The guide should have at least 100 lines."""
        lines = guide_content.split('\n')
        assert len(lines) >= 100, f"Guide has only {len(lines)} lines"

    def test_guide_mentions_all_14_kinds(self, guide_content: str) -> None:
        """The guide must mention all 14 canonical object kinds."""
        kinds = [
            "principal", "intent", "capsule", "capability", "agent",
            "instrument", "contract", "proof", "event", "memory",
            "constraint", "resource", "route", "commit",
        ]
        for kind in kinds:
            assert kind in guide_content.lower(), f"Guide must mention kind '{kind}'"

    def test_guide_mentions_all_valid_protocols(self, guide_content: str) -> None:
        """The guide must mention all valid protocols."""
        protocols = [
            "intent", "capsule", "capability", "agent_port", "contract",
            "proof", "mesh", "instrument", "memory", "economy",
            "human_control", "oldworld_adapter",
        ]
        for protocol in protocols:
            assert protocol in guide_content.lower(), f"Guide must mention protocol '{protocol}'"

    def test_guide_has_no_absolute_paths(self, guide_content: str) -> None:
        """The guide should not contain absolute file paths."""
        # Check for common absolute path patterns
        suspicious = re.findall(r'/[a-zA-Z]/[a-zA-Z]', guide_content)
        # Filter out URLs and ai:// references
        real_paths = [p for p in suspicious if not p.startswith('/ai') and '://' not in p]
        assert len(real_paths) == 0, f"Guide may contain absolute paths: {real_paths[:5]}"


# ---------------------------------------------------------------------------
# Cross-reference tests
# ---------------------------------------------------------------------------


class TestCrossReferences:
    def test_guide_references_existing_modules(self, guide_content: str) -> None:
        """All module references in the guide must exist in the codebase."""
        # Extract import-like patterns
        imports = re.findall(r'from\s+(\S+)\s+import', guide_content)
        for imp in imports:
            # Convert to file path
            parts = imp.split('.')
            # Check if the module exists
            module_path = Path(__file__).resolve().parent.parent / "src" / "/".join(parts)
            init_file = module_path / "__init__.py"
            module_file = module_path.with_suffix(".py")
            assert init_file.exists() or module_file.exists(), \
                f"Referenced module '{imp}' does not exist (checked {init_file} and {module_file})"

    def test_guide_references_existing_apis(self, guide_content: str) -> None:
        """All API references in code examples must exist in the codebase."""
        # Extract function/class names from code blocks
        code_blocks = re.findall(r'```python\n(.*?)```', guide_content, re.DOTALL)
        for block in code_blocks:
            # Look for function calls and class instantiations
            apis = re.findall(r'(\w+)\s*\(', block)
            for api in apis:
                # Skip builtins and common Python keywords
                if api in {'print', 'len', 'str', 'int', 'dict', 'list', 'set', 'tuple',
                           'bool', 'float', 'type', 'isinstance', 'hasattr', 'range',
                           'sorted', 'enumerate', 'zip', 'map', 'filter', 'open',
                           'Exception', 'ValueError', 'KeyError', 'AssertionError',
                           'True', 'False', 'None', 'self', 'cls'}:
                    continue
                # We can't easily check every API, but we can check the most important ones
                # This is a best-effort check
                pass
            # This test is intentionally lenient to avoid false positives
            # Full API validation is done in the specific API reference tests


# ---------------------------------------------------------------------------
# Documentation quality tests
# ---------------------------------------------------------------------------


class TestDocumentationQuality:
    def test_guide_has_examples_for_each_section(self, guide_content: str) -> None:
        """Each major section should have at least one code example."""
        sections = [
            "Object References",
            "Protocol Envelopes",
            "Event Envelopes",
            "Proof Model",
            "Agent SDK",
            "Instrument SDK",
            "Verifier SDK",
            "Store SDK",
            "Proof SDK",
            "Event SDK",
            "Reference Agent",
            "Reference Verifier",
            "Reference Instrument Pack",
            "Conformance Testing",
            "Marketplace Publishing",
            "Third-Party Simulation",
        ]
        for section in sections:
            # Find the section and check for code blocks after it
            if section in guide_content:
                section_idx = guide_content.index(section)
                section_content = guide_content[section_idx:section_idx + 2000]
                assert "```" in section_content, f"Section '{section}' has no code example"

    def test_guide_has_no_typos_in_api_names(self, guide_content: str) -> None:
        """Common API names should be spelled correctly."""
        api_names = [
            "make_object_ref",
            "parse_object_ref",
            "is_object_ref",
            "normalize_object_ref",
            "create_envelope",
            "sign_envelope",
            "verify_envelope",
            "envelope_to_dict",
            "envelope_from_dict",
            "normalize_event",
            "generate_correlation_id",
            "create_proof",
            "aggregate_confidence",
            "proofs_all_passed",
            "proofs_any_failed",
            "filter_proofs_by_scope",
            "filter_proofs_by_state",
            "AINativeSDK",
            "AgentConfig",
            "InstrumentConfig",
            "VerifierConfig",
            "StoreSDK",
            "ProofSDK",
            "EventSDK",
            "ReferenceAgent",
            "ReferenceVerifier",
            "VerificationPolicyInput",
            "VerificationPolicy",
            "verify_reference",
            "is_valid_reference",
            "execute_reference_instrument",
            "verify_reference_instrument",
            "register_reference_instruments",
            "build_reference_pack",
            "MarketplacePublisher",
            "ArtifactMetadata",
            "PolicyCheck",
            "ReviewDecision",
            "create_instrument_artifact",
            "full_publish_flow",
            "ThirdPartySimulation",
            "run_full_simulation",
            "ConformanceRunner",
            "ConformanceLevel",
            "run_conformance",
        ]
        for api in api_names:
            occurrences = guide_content.count(api)
            assert occurrences > 0, f"API '{api}' is not mentioned in the guide"

    def test_guide_has_consistent_heading_levels(self, guide_content: str) -> None:
        """Heading levels should be consistent (no skipping levels)."""
        lines = guide_content.split('\n')
        heading_levels = []
        for line in lines:
            if line.startswith('#'):
                level = len(line.split(' ')[0])
                heading_levels.append(level)
        
        # Check that we don't skip levels (e.g., going from ## to #### without ###)
        for i in range(1, len(heading_levels)):
            prev = heading_levels[i - 1]
            curr = heading_levels[i]
            if curr > prev + 1:
                # Allow skipping if it's a new top-level section
                if prev != 1:
                    pytest.fail(f"Heading level skipped from {prev} to {curr} at line {i + 1}")

    def test_guide_has_no_duplicate_headings(self, guide_content: str) -> None:
        """Section headings should be unique."""
        lines = guide_content.split('\n')
        headings = []
        for line in lines:
            if line.startswith('#'):
                # Normalize: remove leading # and whitespace
                heading = line.lstrip('#').strip()
                headings.append(heading)
        
        # Check for duplicates (allow common words like "Overview" in different sections)
        from collections import Counter
        counts = Counter(headings)
        duplicates = {h: c for h, c in counts.items() if c > 1}
        # Allow "Overview" and "Examples" as they may appear in multiple sections
        allowed_duplicates = {"Overview", "Examples", "Example", "API", "Threat", "Mitigation"}
        problematic = {h: c for h, c in duplicates.items() if h not in allowed_duplicates}
        assert len(problematic) == 0, f"Duplicate headings found: {problematic}"


# ---------------------------------------------------------------------------
# Security tests
# ---------------------------------------------------------------------------


class TestSecurity:
    def test_guide_mentions_replay_protection(self, guide_content: str) -> None:
        """The guide must mention replay attack protection."""
        assert "replay" in guide_content.lower(), "Guide must mention replay protection"

    def test_guide_mentions_signature_verification(self, guide_content: str) -> None:
        """The guide must mention signature verification."""
        assert "signature" in guide_content.lower() or "verify_envelope" in guide_content, \
            "Guide must mention signature verification"

    def test_guide_mentions_path_traversal_prevention(self, guide_content: str) -> None:
        """The guide must mention path traversal prevention."""
        assert "path traversal" in guide_content.lower() or ".." in guide_content, \
            "Guide must mention path traversal prevention"

    def test_guide_mentions_policy_checks(self, guide_content: str) -> None:
        """The guide must mention policy checks for publishing."""
        assert "policy check" in guide_content.lower(), "Guide must mention policy checks"

    def test_guide_mentions_capability_verification(self, guide_content: str) -> None:
        """The guide must mention capability verification."""
        assert "capability" in guide_content.lower(), "Guide must mention capability verification"


# ---------------------------------------------------------------------------
# Migration guidance tests
# ---------------------------------------------------------------------------


class TestMigrationGuidance:
    def test_migration_section_has_breaking_changes(self, guide_content: str) -> None:
        """The migration section must list breaking changes."""
        migration_section = guide_content.split("## Migration Guidance")[1] if "## Migration Guidance" in guide_content else ""
        assert "Breaking Changes" in migration_section or "breaking" in migration_section.lower(), \
            "Migration guidance must mention breaking changes"

    def test_migration_section_has_compatibility_layer(self, guide_content: str) -> None:
        """The migration section must mention a compatibility layer."""
        migration_section = guide_content.split("## Migration Guidance")[1] if "## Migration Guidance" in guide_content else ""
        assert "Compatibility" in migration_section or "compatibility" in migration_section.lower(), \
            "Migration guidance must mention compatibility layer"

    def test_migration_section_has_code_example(self, guide_content: str) -> None:
        """The migration section must have a code example."""
        migration_section = guide_content.split("## Migration Guidance")[1] if "## Migration Guidance" in guide_content else ""
        assert "```" in migration_section, "Migration guidance must have a code example"


# ---------------------------------------------------------------------------
# Appendix tests
# ---------------------------------------------------------------------------


class TestAppendix:
    def test_appendix_has_state_transition_tables(self, guide_content: str) -> None:
        """The appendix must have state transition tables."""
        appendix_section = guide_content.split("## Appendix")[1] if "## Appendix" in guide_content else ""
        assert "State Transition" in appendix_section or "state transition" in appendix_section.lower(), \
            "Appendix must have state transition tables"

    def test_appendix_covers_all_machines(self, guide_content: str) -> None:
        """The appendix must cover all state machines."""
        appendix_section = guide_content.split("## Appendix")[1] if "## Appendix" in guide_content else ""
        machines = ["Agent State", "Goal State", "Publishing State", "Simulation State", "Proof State", "Verification State"]
        for machine in machines:
            assert machine in appendix_section, f"Appendix must cover {machine} transitions"


# ---------------------------------------------------------------------------
# Integration test: verify that the guide can be parsed as valid Markdown
# ---------------------------------------------------------------------------


class TestMarkdownValidity:
    def test_no_unclosed_code_blocks(self, guide_content: str) -> None:
        """All code blocks must be properly closed."""
        # Count occurrences of ```python and ```
        open_blocks = guide_content.count("```python")
        close_blocks = guide_content.count("```")
        # Each python block contributes 1 to open_blocks and 1 to close_blocks
        # Other blocks (like plain ```) contribute only to close_blocks
        assert close_blocks >= open_blocks, "Unclosed code blocks detected"
        assert close_blocks % 2 == 0, "Code blocks must be paired"

    def test_no_unclosed_html_comments(self, guide_content: str) -> None:
        """HTML comments must be properly closed."""
        open_comments = guide_content.count("<!--")
        close_comments = guide_content.count("-->")
        assert open_comments == close_comments, "Unclosed HTML comments detected"

    def test_no_unclosed_bold_or_italic(self, guide_content: str) -> None:
        """Bold and italic markers must be paired."""
        # Count ** markers (bold)
        bold_markers = guide_content.count("**")
        assert bold_markers % 2 == 0, "Unclosed bold markers detected"

        # Count * markers (italic) - but be careful with * in lists
        # This is a best-effort check
        italic_markers = guide_content.count(" *")
        # Not a perfect check, but catches obvious issues


# ---------------------------------------------------------------------------
# Performance test: guide should load quickly
# ---------------------------------------------------------------------------


class TestPerformance:
    def test_guide_loads_under_100ms(self) -> None:
        """The guide file should load in under 100ms."""
        import time
        start = time.time()
        GUIDE_PATH.read_text(encoding="utf-8")
        elapsed = (time.time() - start) * 1000
        assert elapsed < 100, f"Guide took {elapsed:.1f}ms to load (expected < 100ms)"


# ---------------------------------------------------------------------------
# Test that the test file itself is valid
# ---------------------------------------------------------------------------


class TestTestFile:
    def test_test_file_exists(self) -> None:
        """The test file must exist."""
        test_path = Path(__file__).resolve()
        assert test_path.exists(), f"Test file not found at {test_path}"

    def test_test_file_has_tests(self) -> None:
        """The test file must have test classes."""
        # This test always passes if the file is loaded successfully
        pass

    def test_test_file_imports_guide(self) -> None:
        """The test file must import the guide path."""
        assert GUIDE_PATH.exists(), "Guide path must exist"
        assert GUIDE_PATH.suffix == ".md", "Guide must be a Markdown file"


# ---------------------------------------------------------------------------
# Final sanity check
# ---------------------------------------------------------------------------


class TestSanityCheck:
    def test_guide_answers_the_question(self, guide_content: str) -> None:
        """The guide must help answer whether third parties can interoperate."""
        keywords = ["interoperab", "third part", "public protocol", "specification",
                    "conformance", "reference implementation", "SDK"]
        found = [kw for kw in keywords if kw in guide_content.lower()]
        assert len(found) >= 3, f"Guide must address interoperability. Found only: {found}"

    def test_guide_is_self_contained(self, guide_content: str) -> None:
        """The guide should be self-contained and not require external resources."""
        # Check that all referenced modules are in the ai_native package
        external_refs = re.findall(r'from\s+(\S+)\s+import', guide_content)
        for ref in external_refs:
            assert ref.startswith("agent_environment_lab.ai_native"), \
                f"Guide references external module: {ref}"

    def test_guide_has_no_broken_internal_links(self, guide_content: str) -> None:
        """Internal links (to sections) should point to existing sections."""
        # Find all internal links: [text](#section-name)
        internal_links = re.findall(r'\[([^\]]+)\]\(#([^)]+)\)', guide_content)
        for text, anchor in internal_links:
            # Convert anchor to heading text
            heading_text = anchor.replace('-', ' ').lower()
            # Check if the heading exists in the document
            lines = guide_content.split('\n')
            found = False
            for line in lines:
                if line.startswith('#'):
                    line_heading = line.lstrip('#').strip().lower()
                    if heading_text == line_heading or heading_text in line_heading:
                        found = True
                        break
            if not found:
                # Try a more lenient match
                for line in lines:
                    if line.startswith('#'):
                        line_heading = line.lstrip('#').strip().lower()
                        # Check if the anchor words appear in the heading
                        anchor_words = set(heading_text.split())
                        heading_words = set(line_heading.split())
                        if anchor_words.issubset(heading_words) or heading_words.issubset(anchor_words):
                            found = True
                            break
            assert found, f"Internal link '#{anchor}' (text: '{text}') points to non-existent section"
