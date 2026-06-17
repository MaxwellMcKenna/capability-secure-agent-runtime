"""
Tests for the ArchitectureGuardrailEvaluator module.

Covers:
- Success: clean code passes all guardrails
- Denial/failure: code with app wrapper, browser automation, ambient authority,
  unverified side effects, hidden state, non-portable protocols
- Serialization roundtrip for GuardrailReport and GuardrailVerdict
- Edge case: empty text, disabled kinds, file read error
"""

import json
import os
import tempfile
import pytest

from agent_environment_lab.ai_native.architecture_guardrail_evaluator import (
    ArchitectureGuardrailEvaluator,
    GuardrailKind,
    GuardrailVerdict,
    GuardrailReport,
    Verdict,
    evaluate_text,
    evaluate_code,
    evaluate_file,
    InvalidGuardrailKindError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def evaluator() -> ArchitectureGuardrailEvaluator:
    return ArchitectureGuardrailEvaluator()


@pytest.fixture
def clean_code() -> str:
    return """
def add(a: int, b: int) -> int:
    return a + b

class Calculator:
    def multiply(self, x: float, y: float) -> float:
        return x * y
"""


@pytest.fixture
def app_wrapper_code() -> str:
    return """
import subprocess

def run_command(cmd: str) -> str:
    result = subprocess.run(cmd, shell=True, capture_output=True)
    return result.stdout.decode()
"""


@pytest.fixture
def browser_automation_code() -> str:
    return """
from selenium import webdriver

def open_browser() -> None:
    driver = webdriver.Chrome()
    driver.get("https://example.com")
"""


@pytest.fixture
def ambient_authority_code() -> str:
    return """
import os
import sys

def get_config() -> str:
    api_key = os.environ.get("API_KEY")
    return api_key or sys.argv[1]
"""


@pytest.fixture
def unverified_side_effect_code() -> str:
    return """
import requests

def send_data(url: str, data: dict) -> None:
    response = requests.post(url, json=data)
    return response.json()
"""


@pytest.fixture
def hidden_state_code() -> str:
    return """
counter = 0

def increment() -> int:
    global counter
    counter += 1
    return counter
"""


@pytest.fixture
def non_portable_protocol_code() -> str:
    return """
import sys
import platform

def check_os() -> str:
    return platform.system()
"""


# ---------------------------------------------------------------------------
# Success: clean code passes all guardrails
# ---------------------------------------------------------------------------


class TestCleanCode:
    def test_clean_code_passes_all(self, evaluator: ArchitectureGuardrailEvaluator, clean_code: str) -> None:
        report = evaluator.evaluate_code(clean_code, source="clean_code.py")
        assert report.passed == len(GuardrailKind)
        assert report.failed == 0
        assert report.skipped == 0
        assert report.errors == 0
        assert report.total_checks == len(GuardrailKind)
        for verdict_dict in report.verdicts:
            assert verdict_dict["verdict"] == Verdict.PASS.value

    def test_clean_text_passes_all(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        text = "This is a simple text without any dangerous patterns."
        report = evaluator.evaluate_text(text, source="clean.txt")
        assert report.passed == len(GuardrailKind)
        assert report.failed == 0

    def test_clean_manifest_passes_all(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        manifest = {
            "name": "test-instrument",
            "version": "1.0.0",
            "actions": ["compute", "transform"],
        }
        report = evaluator.evaluate_manifest(manifest, source="manifest.json")
        assert report.passed == len(GuardrailKind)
        assert report.failed == 0


# ---------------------------------------------------------------------------
# Denial/failure: each guardrail kind detects violations
# ---------------------------------------------------------------------------


class TestAppWrapperDetection:
    def test_subprocess_run_detected(self, evaluator: ArchitectureGuardrailEvaluator, app_wrapper_code: str) -> None:
        report = evaluator.evaluate_code(app_wrapper_code, source="app_wrapper.py")
        app_wrapper_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.APP_WRAPPER.value:
                app_wrapper_verdict = v
                break
        assert app_wrapper_verdict is not None
        assert app_wrapper_verdict["verdict"] == Verdict.FAIL.value
        assert len(app_wrapper_verdict["matched_patterns"]) > 0
        assert "subprocess.run" in app_wrapper_verdict["message"] or "subprocess" in app_wrapper_verdict["message"]

    def test_os_system_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import os\nos.system('ls')"
        report = evaluator.evaluate_code(code)
        app_wrapper_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.APP_WRAPPER.value:
                app_wrapper_verdict = v
                break
        assert app_wrapper_verdict is not None
        assert app_wrapper_verdict["verdict"] == Verdict.FAIL.value

    def test_webbrowser_open_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import webbrowser\nwebbrowser.open('https://example.com')"
        report = evaluator.evaluate_code(code)
        app_wrapper_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.APP_WRAPPER.value:
                app_wrapper_verdict = v
                break
        assert app_wrapper_verdict is not None
        assert app_wrapper_verdict["verdict"] == Verdict.FAIL.value


class TestBrowserAutomationDetection:
    def test_selenium_detected(self, evaluator: ArchitectureGuardrailEvaluator, browser_automation_code: str) -> None:
        report = evaluator.evaluate_code(browser_automation_code, source="browser.py")
        browser_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.BROWSER_AUTOMATION.value:
                browser_verdict = v
                break
        assert browser_verdict is not None
        assert browser_verdict["verdict"] == Verdict.FAIL.value
        assert "selenium" in browser_verdict["message"]

    def test_playwright_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "from playwright.sync_api import sync_playwright"
        report = evaluator.evaluate_code(code)
        browser_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.BROWSER_AUTOMATION.value:
                browser_verdict = v
                break
        assert browser_verdict is not None
        assert browser_verdict["verdict"] == Verdict.FAIL.value

    def test_webdriver_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "from selenium.webdriver import Chrome"
        report = evaluator.evaluate_code(code)
        browser_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.BROWSER_AUTOMATION.value:
                browser_verdict = v
                break
        assert browser_verdict is not None
        assert browser_verdict["verdict"] == Verdict.FAIL.value


class TestAmbientAuthorityDetection:
    def test_os_environ_detected(self, evaluator: ArchitectureGuardrailEvaluator, ambient_authority_code: str) -> None:
        report = evaluator.evaluate_code(ambient_authority_code, source="ambient.py")
        ambient_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.AMBIENT_AUTHORITY.value:
                ambient_verdict = v
                break
        assert ambient_verdict is not None
        assert ambient_verdict["verdict"] == Verdict.FAIL.value
        assert "os.environ" in ambient_verdict["message"] or "environ" in ambient_verdict["message"]

    def test_argparse_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import argparse\nparser = argparse.ArgumentParser()"
        report = evaluator.evaluate_code(code)
        ambient_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.AMBIENT_AUTHORITY.value:
                ambient_verdict = v
                break
        assert ambient_verdict is not None
        assert ambient_verdict["verdict"] == Verdict.FAIL.value

    def test_sys_argv_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import sys\nprint(sys.argv)"
        report = evaluator.evaluate_code(code)
        ambient_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.AMBIENT_AUTHORITY.value:
                ambient_verdict = v
                break
        assert ambient_verdict is not None
        assert ambient_verdict["verdict"] == Verdict.FAIL.value


class TestUnverifiedSideEffectDetection:
    def test_requests_post_detected(self, evaluator: ArchitectureGuardrailEvaluator, unverified_side_effect_code: str) -> None:
        report = evaluator.evaluate_code(unverified_side_effect_code, source="side_effect.py")
        side_effect_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.UNVERIFIED_SIDE_EFFECT.value:
                side_effect_verdict = v
                break
        assert side_effect_verdict is not None
        assert side_effect_verdict["verdict"] == Verdict.FAIL.value
        assert "requests" in side_effect_verdict["message"]

    def test_file_write_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "with open('output.txt', 'w') as f:\n    f.write('hello')"
        report = evaluator.evaluate_code(code)
        side_effect_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.UNVERIFIED_SIDE_EFFECT.value:
                side_effect_verdict = v
                break
        assert side_effect_verdict is not None
        assert side_effect_verdict["verdict"] == Verdict.FAIL.value

    def test_socket_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import socket\ns = socket.socket()"
        report = evaluator.evaluate_code(code)
        side_effect_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.UNVERIFIED_SIDE_EFFECT.value:
                side_effect_verdict = v
                break
        assert side_effect_verdict is not None
        assert side_effect_verdict["verdict"] == Verdict.FAIL.value


class TestHiddenStateDetection:
    def test_global_detected(self, evaluator: ArchitectureGuardrailEvaluator, hidden_state_code: str) -> None:
        report = evaluator.evaluate_code(hidden_state_code, source="hidden_state.py")
        hidden_state_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.HIDDEN_STATE.value:
                hidden_state_verdict = v
                break
        assert hidden_state_verdict is not None
        assert hidden_state_verdict["verdict"] == Verdict.FAIL.value
        assert "global" in hidden_state_verdict["message"]

    def test_nonlocal_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = """
def outer():
    x = 0
    def inner():
        nonlocal x
        x += 1
    return inner
"""
        report = evaluator.evaluate_code(code)
        hidden_state_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.HIDDEN_STATE.value:
                hidden_state_verdict = v
                break
        assert hidden_state_verdict is not None
        assert hidden_state_verdict["verdict"] == Verdict.FAIL.value

    def test_dict_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "obj.__dict__['key'] = 'value'"
        report = evaluator.evaluate_code(code)
        hidden_state_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.HIDDEN_STATE.value:
                hidden_state_verdict = v
                break
        assert hidden_state_verdict is not None
        assert hidden_state_verdict["verdict"] == Verdict.FAIL.value


class TestNonPortableProtocolDetection:
    def test_platform_system_detected(self, evaluator: ArchitectureGuardrailEvaluator, non_portable_protocol_code: str) -> None:
        report = evaluator.evaluate_code(non_portable_protocol_code, source="non_portable.py")
        non_portable_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.NON_PORTABLE_PROTOCOL.value:
                non_portable_verdict = v
                break
        assert non_portable_verdict is not None
        assert non_portable_verdict["verdict"] == Verdict.FAIL.value
        assert "platform.system" in non_portable_verdict["message"] or "platform" in non_portable_verdict["message"]

    def test_winreg_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import winreg\nkey = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, 'SOFTWARE')"
        report = evaluator.evaluate_code(code)
        non_portable_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.NON_PORTABLE_PROTOCOL.value:
                non_portable_verdict = v
                break
        assert non_portable_verdict is not None
        assert non_portable_verdict["verdict"] == Verdict.FAIL.value

    def test_ctypes_detected(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import ctypes\nlibc = ctypes.cdll.LoadLibrary('libc.so.6')"
        report = evaluator.evaluate_code(code)
        non_portable_verdict = None
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.NON_PORTABLE_PROTOCOL.value:
                non_portable_verdict = v
                break
        assert non_portable_verdict is not None
        assert non_portable_verdict["verdict"] == Verdict.FAIL.value


# ---------------------------------------------------------------------------
# Serialization roundtrip
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_guardrail_verdict_roundtrip(self) -> None:
        verdict = GuardrailVerdict(
            guardrail_kind=GuardrailKind.APP_WRAPPER.value,
            verdict=Verdict.FAIL.value,
            message="test message",
            matched_patterns=["pattern1", "pattern2"],
            line_numbers=[1, 5],
            evidence={"key": "value"},
        )
        data = verdict.to_dict()
        restored = GuardrailVerdict.from_dict(data)
        assert restored.guardrail_kind == verdict.guardrail_kind
        assert restored.verdict == verdict.verdict
        assert restored.message == verdict.message
        assert restored.matched_patterns == verdict.matched_patterns
        assert restored.line_numbers == verdict.line_numbers
        assert restored.evidence == verdict.evidence

    def test_guardrail_report_roundtrip(self, evaluator: ArchitectureGuardrailEvaluator, clean_code: str) -> None:
        report = evaluator.evaluate_code(clean_code, source="test.py")
        data = report.to_dict()
        restored = GuardrailReport.from_dict(data)
        assert restored.report_id == report.report_id
        assert restored.timestamp == report.timestamp
        assert restored.source == report.source
        assert restored.total_checks == report.total_checks
        assert restored.passed == report.passed
        assert restored.failed == report.failed
        assert restored.skipped == report.skipped
        assert restored.errors == report.errors
        assert len(restored.verdicts) == len(report.verdicts)
        assert restored.summary == report.summary

    def test_guardrail_report_json_roundtrip(self, evaluator: ArchitectureGuardrailEvaluator, clean_code: str) -> None:
        report = evaluator.evaluate_code(clean_code, source="test.py")
        json_str = report.to_json()
        restored = GuardrailReport.from_json(json_str)
        assert restored.report_id == report.report_id
        assert restored.passed == report.passed

    def test_evaluator_serialization_methods(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        verdict = GuardrailVerdict(
            guardrail_kind=GuardrailKind.APP_WRAPPER.value,
            verdict=Verdict.FAIL.value,
        )
        data = evaluator.verdict_to_dict(verdict)
        restored = evaluator.verdict_from_dict(data)
        assert restored.guardrail_kind == verdict.guardrail_kind

        report = GuardrailReport(
            report_id="test",
            timestamp="2025-01-01T00:00:00Z",
            source="test",
        )
        data = evaluator.report_to_dict(report)
        restored = evaluator.report_from_dict(data)
        assert restored.report_id == report.report_id


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_text(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        report = evaluator.evaluate_text("", source="empty.txt")
        assert report.passed == len(GuardrailKind)
        assert report.failed == 0
        assert report.total_checks == len(GuardrailKind)

    def test_empty_code(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        report = evaluator.evaluate_code("", source="empty.py")
        assert report.passed == len(GuardrailKind)
        assert report.failed == 0

    def test_disabled_kinds(self) -> None:
        evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=["app_wrapper"])
        report = evaluator.evaluate_text("import subprocess")
        assert report.total_checks == len(GuardrailKind)
        assert report.passed == 0
        assert report.failed == 1
        assert report.skipped == len(GuardrailKind) - 1

    def test_disabled_kinds_all_pass(self) -> None:
        evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=["app_wrapper"])
        report = evaluator.evaluate_text("clean text")
        assert report.passed == 1
        assert report.failed == 0
        assert report.skipped == len(GuardrailKind) - 1

    def test_invalid_guardrail_kind(self) -> None:
        with pytest.raises(InvalidGuardrailKindError):
            ArchitectureGuardrailEvaluator(enabled_kinds=["invalid_kind"])

    def test_is_kind_enabled(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        assert evaluator.is_kind_enabled("app_wrapper") is True
        assert evaluator.is_kind_enabled("browser_automation") is True

    def test_is_kind_enabled_invalid(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        with pytest.raises(InvalidGuardrailKindError):
            evaluator.is_kind_enabled("invalid_kind")

    def test_get_enabled_kinds(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        kinds = evaluator.get_enabled_kinds()
        assert len(kinds) == len(GuardrailKind)
        for kind in GuardrailKind:
            assert kind.value in kinds

    def test_get_enabled_kinds_subset(self) -> None:
        evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=["app_wrapper", "hidden_state"])
        kinds = evaluator.get_enabled_kinds()
        assert kinds == ["app_wrapper", "hidden_state"]

    def test_file_read_error(self) -> None:
        report = evaluate_file("/nonexistent/path/file.py")
        assert report.errors == 1
        assert "Error reading file" in report.summary

    def test_file_evaluation(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("def add(a, b): return a + b\n")
            f.flush()
            filepath = f.name
        try:
            report = evaluate_file(filepath)
            assert report.passed == len(GuardrailKind)
            assert report.failed == 0
        finally:
            os.unlink(filepath)

    def test_file_with_violations(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("import subprocess\nsubprocess.run(['ls'])\n")
            f.flush()
            filepath = f.name
        try:
            report = evaluate_file(filepath)
            assert report.failed >= 1
        finally:
            os.unlink(filepath)

    def test_multiple_files(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f1:
            f1.write("def add(a, b): return a + b\n")
            f1.flush()
            path1 = f1.name
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f2:
            f2.write("import subprocess\nsubprocess.run(['ls'])\n")
            f2.flush()
            path2 = f2.name
        try:
            evaluator = ArchitectureGuardrailEvaluator()
            report = evaluator.evaluate_files([path1, path2])
            assert report.failed >= 1
            assert report.passed >= 1
        finally:
            os.unlink(path1)
            os.unlink(path2)

    def test_convenience_functions(self) -> None:
        # evaluate_text
        report = evaluate_text("clean text", source="test.txt")
        assert report.passed == len(GuardrailKind)

        # evaluate_code
        report = evaluate_code("import subprocess", source="test.py")
        assert report.failed >= 1

        # evaluate_code with enabled_kinds
        report = evaluate_code("import subprocess", enabled_kinds=["app_wrapper"])
        assert report.failed == 1
        assert report.skipped == len(GuardrailKind) - 1

    def test_manifest_evaluation(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        manifest = {
            "name": "test",
            "actions": ["subprocess.run", "os.system"],
        }
        report = evaluator.evaluate_manifest(manifest, source="manifest.json")
        assert report.failed >= 1

    def test_line_numbers_in_verdict(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = "import subprocess\n\nresult = subprocess.run(['ls'])\n"
        report = evaluator.evaluate_code(code)
        for v in report.verdicts:
            if v["guardrail_kind"] == GuardrailKind.APP_WRAPPER.value:
                assert len(v["line_numbers"]) > 0
                # Line 1 has 'import subprocess', line 3 has 'subprocess.run'
                assert 1 in v["line_numbers"] or 3 in v["line_numbers"]
                break

    def test_multiple_patterns_in_one_file(self, evaluator: ArchitectureGuardrailEvaluator) -> None:
        code = """
import subprocess
import os
import sys
import requests
import platform
"""
        report = evaluator.evaluate_code(code)
        # Should fail multiple guardrails
        assert report.failed >= 4  # app_wrapper, ambient_authority, side_effect, non_portable
        # Should pass hidden_state and browser_automation
        assert report.passed >= 2
