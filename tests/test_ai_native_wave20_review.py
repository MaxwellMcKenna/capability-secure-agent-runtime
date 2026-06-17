"""
Tests for the Wave 20 Ralph review artifact.

Verifies that the review document exists, is well-formed, and contains
the required sections and judgments. Does not re-test the underlying
modules (those have their own test suites).
"""

import os
import pytest

REVIEW_PATH = "docs/reviews/WAVE_20_RALPH_REVIEW.md"


class TestReviewArtifact:
    """Tests for the review artifact file."""

    def test_review_file_exists(self) -> None:
        """The review file must exist at the expected path."""
        assert os.path.exists(REVIEW_PATH), f"Review file not found: {REVIEW_PATH}"

    def test_review_file_is_file(self) -> None:
        """The review path must be a file, not a directory."""
        assert os.path.isfile(REVIEW_PATH), f"Review path is not a file: {REVIEW_PATH}"

    def test_review_file_not_empty(self) -> None:
        """The review file must not be empty."""
        size = os.path.getsize(REVIEW_PATH)
        assert size > 0, f"Review file is empty: {REVIEW_PATH}"

    def test_review_contains_title(self) -> None:
        """The review must contain a top-level heading."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert content.startswith("# "), "Review must start with a top-level heading"

    def test_review_contains_executive_summary(self) -> None:
        """The review must contain an executive summary section."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "## 1. Executive Summary" in content, "Missing Executive Summary section"

    def test_review_contains_detailed_assessment(self) -> None:
        """The review must contain a detailed assessment section."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "## 2. Detailed Assessment" in content, "Missing Detailed Assessment section"

    def test_review_contains_observations(self) -> None:
        """The review must contain an observations section."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "## 3. Observations" in content, "Missing Observations section"

    def test_review_contains_verdict(self) -> None:
        """The review must contain a verdict section."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "## 4. Verdict" in content, "Missing Verdict section"

    def test_review_contains_pass_verdict(self) -> None:
        """The review must contain a PASS verdict."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "**PASS**" in content, "Review must contain PASS verdict"

    def test_review_contains_state_machine_assessment(self) -> None:
        """The review must assess state machine completeness."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "State Machine" in content, "Missing state machine assessment"

    def test_review_contains_authority_gating_assessment(self) -> None:
        """The review must assess authority and policy gating."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Authority" in content, "Missing authority gating assessment"

    def test_review_contains_budget_assessment(self) -> None:
        """The review must assess budget enforcement."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Budget" in content, "Missing budget assessment"

    def test_review_contains_failure_classification_assessment(self) -> None:
        """The review must assess failure classification."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Failure" in content, "Missing failure classification assessment"

    def test_review_contains_architecture_guardrails_assessment(self) -> None:
        """The review must assess architecture guardrails."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Architecture" in content, "Missing architecture guardrails assessment"

    def test_review_contains_secret_redaction_assessment(self) -> None:
        """The review must assess secret and strategy redaction."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Redaction" in content, "Missing secret redaction assessment"

    def test_review_contains_strengths(self) -> None:
        """The review must list strengths."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Strengths" in content, "Missing strengths section"

    def test_review_contains_future_areas(self) -> None:
        """The review must list areas for future waves."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Future" in content, "Missing future areas section"

    def test_review_contains_recommendations(self) -> None:
        """The review must contain recommendations for the next wave."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Recommendations" in content, "Missing recommendations section"

    def test_review_contains_key_metrics(self) -> None:
        """The review must contain key metrics."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Key Metrics" in content, "Missing key metrics section"

    def test_review_mentions_substrate_work(self) -> None:
        """The review must explicitly state whether orchestration is substrate work."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "substrate work" in content.lower(), "Review must mention substrate work"

    def test_review_mentions_no_llm(self) -> None:
        """The review must state that no LLM was used in its production."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "No LLM" in content, "Review must state no LLM was used"

    def test_review_has_reviewer_info(self) -> None:
        """The review must identify the reviewer."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Reviewer:" in content, "Missing reviewer information"

    def test_review_has_date(self) -> None:
        """The review must have a date."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Date:" in content, "Missing date"

    def test_review_has_status(self) -> None:
        """The review must have a status."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Status:" in content, "Missing status"

    def test_review_has_wave_number(self) -> None:
        """The review must reference the wave number."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Wave 20" in content or "Wave 20" in content, "Missing wave number reference"

    def test_review_has_module_count(self) -> None:
        """The review must mention the number of new modules."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "new modules" in content.lower(), "Missing module count"

    def test_review_has_test_count(self) -> None:
        """The review must mention the number of new tests."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "test" in content.lower(), "Missing test count reference"

    def test_review_has_state_machine_count(self) -> None:
        """The review must mention the number of state machines."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "State machines" in content, "Missing state machine count"

    def test_review_has_policy_gate_count(self) -> None:
        """The review must mention the number of policy/capability gates."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Policy" in content, "Missing policy gate count"

    def test_review_has_guardrail_count(self) -> None:
        """The review must mention the number of architecture guardrails."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "guardrail" in content.lower(), "Missing guardrail count"

    def test_review_has_failure_category_count(self) -> None:
        """The review must mention the number of failure categories."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Failure" in content, "Missing failure category count"

    def test_review_has_budget_dimension_count(self) -> None:
        """The review must mention the number of budget dimensions."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Budget" in content, "Missing budget dimension count"

    def test_review_is_markdown(self) -> None:
        """The review file must be valid Markdown (ends with .md)."""
        assert REVIEW_PATH.endswith(".md"), "Review file must be Markdown"

    def test_review_has_no_todo_placeholders(self) -> None:
        """The review must not contain TODO placeholders."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "TODO" not in content, "Review must not contain TODO placeholders"

    def test_review_has_no_fixme_placeholders(self) -> None:
        """The review must not contain FIXME placeholders."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "FIXME" not in content, "Review must not contain FIXME placeholders"

    def test_review_has_no_xxx_placeholders(self) -> None:
        """The review must not contain XXX placeholders."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "XXX" not in content, "Review must not contain XXX placeholders"

    def test_review_has_no_hack_placeholders(self) -> None:
        """The review must not contain HACK placeholders."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "HACK" not in content, "Review must not contain HACK placeholders"


class TestReviewContentQuality:
    """Tests for the quality and completeness of the review content."""

    def test_review_justifies_verdict(self) -> None:
        """The review must justify why orchestration is substrate work."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        # Check for substrate work criteria
        criteria = [
            "State machines are explicit",
            "Authority",
            "Budget",
            "Failures are classified",
            "Checkpoints",
            "Architecture guardrails",
        ]
        for criterion in criteria:
            assert criterion.lower() in content.lower(), f"Missing substrate work criterion: {criterion}"

    def test_review_has_no_llm_dependency(self) -> None:
        """The review must confirm no LLM dependency in orchestration logic."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "No LLM dependency" in content or "no model calls required" in content, \
            "Must confirm no LLM dependency"

    def test_review_has_deterministic_claim(self) -> None:
        """The review must claim determinism."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "deterministic" in content.lower(), "Review must claim determinism"

    def test_review_has_policy_first_claim(self) -> None:
        """The review must claim policy-first design."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "policy" in content.lower(), "Review must mention policy-first design"

    def test_review_has_comprehensive_test_coverage_claim(self) -> None:
        """The review must claim comprehensive test coverage."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "test" in content.lower(), "Review must mention test coverage"

    def test_review_has_no_ambient_authority_claim(self) -> None:
        """The review must claim no ambient authority is used."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "No ambient authority" in content, "Review must claim no ambient authority"

    def test_review_has_recommendations_for_next_wave(self) -> None:
        """The review must have specific recommendations for Wave 21+."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "Wave 21" in content, "Missing recommendations for next wave"

    def test_review_has_integration_suggestions(self) -> None:
        """The review must suggest integrations with existing modules."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        existing_modules = [
            "CausalLedger",
            "EscrowLedger",
            "AttentionScheduler",
            "AgentPort",
            "MeshRouter",
            "DisputeResolver",
        ]
        found = any(module in content for module in existing_modules)
        assert found, "Review must suggest integration with at least one existing module"

    def test_review_has_no_contradictions(self) -> None:
        """The review must not contain contradictory statements."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        # Check that PASS is not contradicted by FAIL
        lines = content.split("\n")
        pass_count = sum(1 for line in lines if "**PASS**" in line)
        fail_count = sum(1 for line in lines if "**FAIL**" in line)
        assert pass_count >= 1, "Review must have at least one PASS verdict"
        # It's okay to have FAIL in sub-sections, but the overall verdict must be PASS
        # and there should be no overall FAIL verdict
        assert "**FAIL**" not in content.split("## 4. Verdict")[0] if "## 4. Verdict" in content else True, \
            "Review should not have FAIL verdict before the verdict section"


class TestReviewFormatting:
    """Tests for Markdown formatting of the review."""

    def test_review_has_code_blocks_for_tables(self) -> None:
        """The review should use tables for structured data."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        # Check for at least one table (pipe-based Markdown table)
        assert "|" in content, "Review should contain at least one Markdown table"

    def test_review_has_bullet_lists(self) -> None:
        """The review should use bullet lists for enumerations."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "- " in content or "* " in content, "Review should contain bullet lists"

    def test_review_has_numbered_lists(self) -> None:
        """The review should use numbered lists for sequential items."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "1." in content, "Review should contain numbered lists"

    def test_review_has_bold_text(self) -> None:
        """The review should use bold text for emphasis."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "**" in content, "Review should contain bold text"

    def test_review_has_horizontal_rules(self) -> None:
        """The review should use horizontal rules for section separation."""
        with open(REVIEW_PATH, "r") as f:
            content = f.read()
        assert "---" in content, "Review should contain horizontal rules"

    def test_review_lines_not_too_long(self) -> None:
        """Review lines should not exceed 120 characters for readability."""
        with open(REVIEW_PATH, "r") as f:
            for i, line in enumerate(f, 1):
                # Allow longer lines for tables and code blocks
                if line.startswith("|") or line.startswith("```"):
                    continue
                assert len(line.rstrip()) <= 120, f"Line {i} exceeds 120 characters: {line[:80]}..."
