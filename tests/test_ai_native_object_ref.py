"""
Tests for the AI-native object reference module.
"""

import unittest

from agent_environment_lab.ai_native.object_ref import (
    ObjectRef,
    InvalidObjectRefError,
    UnknownKindError,
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    normalize_object_ref,
    VALID_KINDS,
)


class TestMakeObjectRef(unittest.TestCase):
    """Tests for make_object_ref."""

    def test_make_valid_ref_for_every_kind(self):
        for kind in sorted(VALID_KINDS):
            ref = make_object_ref(kind, "test-123")
            expected = f"ai://{kind}/test-123"
            self.assertEqual(ref, expected)

    def test_make_ref_with_id_containing_dot(self):
        ref = make_object_ref("intent", "my.intent.1")
        self.assertEqual(ref, "ai://intent/my.intent.1")

    def test_make_ref_with_id_containing_underscore(self):
        ref = make_object_ref("agent", "my_agent_1")
        self.assertEqual(ref, "ai://agent/my_agent_1")

    def test_make_ref_with_id_containing_hyphen(self):
        ref = make_object_ref("capsule", "my-capsule-1")
        self.assertEqual(ref, "ai://capsule/my-capsule-1")

    def test_make_ref_raises_unknown_kind(self):
        with self.assertRaises(UnknownKindError):
            make_object_ref("unknown_kind", "test-123")

    def test_make_ref_raises_empty_id(self):
        with self.assertRaises(ValueError):
            make_object_ref("intent", "")

    def test_make_ref_raises_id_with_slash(self):
        with self.assertRaises(ValueError):
            make_object_ref("intent", "test/123")

    def test_make_ref_raises_id_with_query(self):
        with self.assertRaises(ValueError):
            make_object_ref("intent", "test?query=1")

    def test_make_ref_raises_id_with_fragment(self):
        with self.assertRaises(ValueError):
            make_object_ref("intent", "test#frag")

    def test_make_ref_raises_id_with_path_traversal(self):
        with self.assertRaises(ValueError):
            make_object_ref("intent", "../test")


class TestParseObjectRef(unittest.TestCase):
    """Tests for parse_object_ref."""

    def test_parse_valid_ref_for_every_kind(self):
        for kind in sorted(VALID_KINDS):
            ref = f"ai://{kind}/test-123"
            parsed = parse_object_ref(ref)
            self.assertIsInstance(parsed, ObjectRef)
            self.assertEqual(parsed.kind, kind)
            self.assertEqual(parsed.object_id, "test-123")

    def test_parse_ref_with_complex_id(self):
        ref = "ai://intent/my.intent_1-2"
        parsed = parse_object_ref(ref)
        self.assertEqual(parsed.kind, "intent")
        self.assertEqual(parsed.object_id, "my.intent_1-2")

    def test_parse_ref_roundtrip(self):
        ref = "ai://agent/my-agent-42"
        parsed = parse_object_ref(ref)
        self.assertEqual(str(parsed), ref)

    def test_parse_empty_ref_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("")

    def test_parse_wrong_scheme_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("http://intent/test")

    def test_parse_missing_kind_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai:///test")

    def test_parse_missing_id_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/")

    def test_parse_missing_both_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://")

    def test_parse_unknown_kind_raises(self):
        with self.assertRaises(UnknownKindError):
            parse_object_ref("ai://unknown/test")

    def test_parse_extra_path_segment_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/test/extra")

    def test_parse_query_string_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/test?query=1")

    def test_parse_fragment_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/test#frag")

    def test_parse_path_traversal_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/../test")

    def test_parse_id_with_invalid_characters_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/test@123")

    def test_parse_id_with_space_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            parse_object_ref("ai://intent/test 123")


class TestIsObjectRef(unittest.TestCase):
    """Tests for is_object_ref."""

    def test_is_object_ref_valid(self):
        for kind in sorted(VALID_KINDS):
            ref = f"ai://{kind}/test-123"
            self.assertTrue(is_object_ref(ref))

    def test_is_object_ref_invalid_scheme(self):
        self.assertFalse(is_object_ref("http://intent/test"))

    def test_is_object_ref_empty(self):
        self.assertFalse(is_object_ref(""))

    def test_is_object_ref_unknown_kind(self):
        self.assertFalse(is_object_ref("ai://unknown/test"))

    def test_is_object_ref_missing_id(self):
        self.assertFalse(is_object_ref("ai://intent/"))

    def test_is_object_ref_extra_segment(self):
        self.assertFalse(is_object_ref("ai://intent/test/extra"))

    def test_is_object_ref_query_string(self):
        self.assertFalse(is_object_ref("ai://intent/test?query=1"))

    def test_is_object_ref_fragment(self):
        self.assertFalse(is_object_ref("ai://intent/test#frag"))

    def test_is_object_ref_path_traversal(self):
        self.assertFalse(is_object_ref("ai://intent/../test"))


class TestNormalizeObjectRef(unittest.TestCase):
    """Tests for normalize_object_ref."""

    def test_normalize_valid_ref(self):
        ref = "ai://intent/test-123"
        normalized = normalize_object_ref(ref)
        self.assertEqual(normalized, ref)

    def test_normalize_returns_canonical_form(self):
        # Even if input has extra whitespace or different casing (but kind is lowercase)
        ref = "ai://intent/test-123"
        normalized = normalize_object_ref(ref)
        self.assertEqual(normalized, "ai://intent/test-123")

    def test_normalize_roundtrip(self):
        for kind in sorted(VALID_KINDS):
            ref = f"ai://{kind}/some-id"
            normalized = normalize_object_ref(ref)
            self.assertEqual(normalized, ref)

    def test_normalize_invalid_raises(self):
        with self.assertRaises(InvalidObjectRefError):
            normalize_object_ref("ai://intent/")

    def test_normalize_unknown_kind_raises(self):
        with self.assertRaises(UnknownKindError):
            normalize_object_ref("ai://unknown/test")


class TestObjectRefDataclass(unittest.TestCase):
    """Tests for the ObjectRef dataclass."""

    def test_object_ref_creation(self):
        ref = ObjectRef(kind="intent", object_id="test-123")
        self.assertEqual(ref.kind, "intent")
        self.assertEqual(ref.object_id, "test-123")

    def test_object_ref_str(self):
        ref = ObjectRef(kind="intent", object_id="test-123")
        self.assertEqual(str(ref), "ai://intent/test-123")

    def test_object_ref_repr(self):
        ref = ObjectRef(kind="intent", object_id="test-123")
        expected = "ObjectRef(kind='intent', object_id='test-123')"
        self.assertEqual(repr(ref), expected)

    def test_object_ref_immutable(self):
        ref = ObjectRef(kind="intent", object_id="test-123")
        with self.assertRaises(AttributeError):
            ref.kind = "agent"

    def test_object_ref_equality(self):
        ref1 = ObjectRef(kind="intent", object_id="test-123")
        ref2 = ObjectRef(kind="intent", object_id="test-123")
        self.assertEqual(ref1, ref2)

    def test_object_ref_hashable(self):
        ref = ObjectRef(kind="intent", object_id="test-123")
        s = {ref}
        self.assertIn(ref, s)


class TestValidKinds(unittest.TestCase):
    """Tests that VALID_KINDS matches schemas.py."""

    def test_all_expected_kinds_present(self):
        expected_kinds = {
            "principal", "intent", "capsule", "capability", "agent",
            "instrument", "contract", "proof", "event", "memory",
            "constraint", "resource", "route", "commit",
        }
        self.assertEqual(VALID_KINDS, frozenset(expected_kinds))


if __name__ == "__main__":
    unittest.main()
