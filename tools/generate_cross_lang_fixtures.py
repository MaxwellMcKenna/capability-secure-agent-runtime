#!/usr/bin/env python3
"""Regenerate deterministic Python/TypeScript capability signature fixtures."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KEY_HEX = "00112233445566778899aabbccddeeff102132435465768798a9babbdcddedef"
ED25519_TEST_SEED_HEX = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
ED25519_TEST_PUBLIC_HEX = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
ED25519_TEST_KEY_NOTE = "TEST KEY DO NOT USE"


def _python_fixture() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from agent_environment_lab.capabilities import CapabilityGate

    gate = CapabilityGate(signing_key=bytes.fromhex(KEY_HEX))
    token = gate.issue(
        token_id="cap_py_cross_0001",
        subject="agent:cross-lang-python",
        adapter="fixture",
        allowed_actions=("send_reply",),
        granted_capabilities=("triage:send_external",),
        target_ids=("msg_cross",),
        caveats=("require_param:reviewed=true", "expires:2035-01-01T00:00:00Z"),
        expires_at="2035-01-02T00:00:00Z",
        parent_id=None,
    )
    return {"key_hex": KEY_HEX, "token": token.to_dict()}


def _python_eddsa_fixture() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from agent_environment_lab.capabilities import CapabilityGate, ed25519_public_key_from_seed

    seed = bytes.fromhex(ED25519_TEST_SEED_HEX)
    public_key = ed25519_public_key_from_seed(seed)
    if public_key.hex() != ED25519_TEST_PUBLIC_HEX:
        raise SystemExit("Ed25519 test public key mismatch")
    gate = CapabilityGate(signing_key=seed)
    token = gate.issue(
        token_id="cap_py_eddsa_cross_0001",
        subject="agent:cross-lang-python",
        adapter="fixture",
        allowed_actions=("send_reply",),
        granted_capabilities=("triage:send_external",),
        target_ids=("msg_cross",),
        caveats=("require_param:reviewed=true", "expires:2035-01-01T00:00:00Z"),
        expires_at="2035-01-02T00:00:00Z",
        parent_id=None,
        alg="EdDSA",
        iss="https://issuer.example.test",
        aud="fixture",
        kid="test-ed25519-1",
    )
    return {
        "private_key_note": ED25519_TEST_KEY_NOTE,
        "seed_hex": ED25519_TEST_SEED_HEX,
        "public_key_hex": public_key.hex(),
        "token": token.to_dict(),
    }


def _typescript_fixture() -> dict:
    npm = "npm"
    dist = ROOT / "typescript" / "dist" / "src" / "capabilities.js"

    code = f"""
import {{ CapabilityGate }} from "./dist/src/capabilities.js";

const keyHex = "{KEY_HEX}";
const gate = new CapabilityGate(Buffer.from(keyHex, "hex"));
const token = gate.issue({{
  token_id: "cap_ts_cross_0001",
  subject: "agent:cross-lang-ts",
  adapter: "fixture",
  allowed_actions: ["send_reply"],
  granted_capabilities: ["triage:send_external"],
  target_ids: ["msg_cross"],
  caveats: ["require_param:reviewed=true", "expires:2035-01-01T00:00:00Z"],
  expires_at: "2035-01-02T00:00:00Z",
  parent_id: null,
}});
console.log(JSON.stringify({{ key_hex: keyHex, token }}, null, 2));
"""
    subprocess.run(
        [npm, "run", "build"],
        cwd=ROOT / "typescript",
        check=True,
        text=True,
        capture_output=True,
    )
    if not dist.exists():
        raise SystemExit(f"missing {dist}; TypeScript build did not produce dist output")
    result = subprocess.run(
        ["node", "--input-type=module", "--eval", code],
        cwd=ROOT / "typescript",
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def _typescript_eddsa_fixture() -> dict:
    npm = "npm"
    dist = ROOT / "typescript" / "dist" / "src" / "capabilities.js"

    code = f"""
import {{ CapabilityGate, ed25519PublicKeyFromSeed }} from "./dist/src/capabilities.js";

const seedHex = "{ED25519_TEST_SEED_HEX}";
const seed = Buffer.from(seedHex, "hex");
const publicKey = ed25519PublicKeyFromSeed(seed);
if (publicKey.toString("hex") !== "{ED25519_TEST_PUBLIC_HEX}") {{
  throw new Error("Ed25519 test public key mismatch");
}}
const gate = new CapabilityGate(seed);
const token = gate.issue({{
  token_id: "cap_ts_eddsa_cross_0001",
  subject: "agent:cross-lang-ts",
  adapter: "fixture",
  allowed_actions: ["send_reply"],
  granted_capabilities: ["triage:send_external"],
  target_ids: ["msg_cross"],
  caveats: ["require_param:reviewed=true", "expires:2035-01-01T00:00:00Z"],
  expires_at: "2035-01-02T00:00:00Z",
  parent_id: null,
  alg: "EdDSA",
  iss: "https://issuer.example.test",
  aud: "fixture",
  kid: "test-ed25519-1",
}});
console.log(JSON.stringify({{
  private_key_note: "{ED25519_TEST_KEY_NOTE}",
  seed_hex: seedHex,
  public_key_hex: publicKey.toString("hex"),
  token,
}}, null, 2));
"""
    subprocess.run(
        [npm, "run", "build"],
        cwd=ROOT / "typescript",
        check=True,
        text=True,
        capture_output=True,
    )
    if not dist.exists():
        raise SystemExit(f"missing {dist}; TypeScript build did not produce dist output")
    result = subprocess.run(
        ["node", "--input-type=module", "--eval", code],
        cwd=ROOT / "typescript",
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> int:
    _write_json(
        ROOT / "typescript" / "test" / "fixtures" / "cross_lang_token.json",
        _python_fixture(),
    )
    _write_json(
        ROOT / "tests" / "fixtures" / "cross_lang_token_from_ts.json",
        _typescript_fixture(),
    )
    _write_json(
        ROOT / "typescript" / "test" / "fixtures" / "cross_lang_eddsa_token.json",
        _python_eddsa_fixture(),
    )
    _write_json(
        ROOT / "tests" / "fixtures" / "cross_lang_eddsa_token_from_ts.json",
        _typescript_eddsa_fixture(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
