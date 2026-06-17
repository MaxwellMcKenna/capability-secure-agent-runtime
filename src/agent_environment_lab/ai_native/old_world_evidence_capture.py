"""
Old-world evidence capture: capture receipts, snapshots, hashes,
API responses, artifacts, and side effects as proof graph evidence.

Provides OldWorldEvidenceCapture that wraps a SideEffectGateway and
optional VerifierMesh to produce Proof objects with explicit state
transitions, enabling later inspection, replay, and verification.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Optional

from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    Evidence,
    VerifierResult,
    create_proof,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class OldWorldEvidenceCapture:
    """
    Captures old-world evidence as Proof objects backed by a SideEffectGateway.

    Every capture goes through the gateway, which enforces capability grants
    and records causal events. The resulting Proof can be later verified
    against a VerifierMesh.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, explicit grant_id, intent_id, and actor_id are required.
    """

    def __init__(
        self,
        gateway: SideEffectGateway,
        verifier_mesh: Optional[VerifierMesh] = None,
    ) -> None:
        """
        Initialize the evidence capturer.

        Args:
            gateway: A SideEffectGateway instance (must include a wallet
                     for capability checks).
            verifier_mesh: Optional VerifierMesh for proof verification.
        """
        self._gateway = gateway
        self._verifier_mesh = verifier_mesh

    # ------------------------------------------------------------------
    # Public capture methods
    # ------------------------------------------------------------------

    def capture_file_hash(
        self,
        path: str,
        grant_id: str,
        intent_id: str = "",
        actor_id: str = "",
        algorithm: str = "sha256",
    ) -> Proof:
        """
        Capture the hash of a file as evidence.

        Requires a grant that allows filesystem read on the target path.

        Returns a Proof with claim about the hash, evidence containing the
        hash and algorithm, and state PENDING (if successful) or FAILED.
        """
        claim = f"File hash capture: {path} (algorithm={algorithm})"

        # Read the file via side-effect gateway
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": path},
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(
                claim=claim,
                error=result.error or "Unknown error",
            )

        content = result.data.get("content", "") if result.data else ""
        try:
            h = hashlib.new(algorithm)
            h.update(content.encode("utf-8", errors="replace"))
            digest = h.hexdigest()
        except ValueError as e:
            return self._failed_proof(claim=claim, error=str(e))

        proof = create_proof(claim=claim)
        proof.scope = {
            "kind": "old_world_evidence",
            "resource_ref": f"file://{path}",
            "constraints": {},
        }
        proof.evidence = [
            asdict(Evidence(
                description=f"File hash ({algorithm})",
                data={
                    "hash": digest,
                    "algorithm": algorithm,
                    "content_hash_algorithm": algorithm,
                    "gateway_event_id": result.event_id,
                },
                source=path,
            ))
        ]
        return proof

    def capture_git_status(
        self,
        grant_id: str,
        intent_id: str = "",
        actor_id: str = "",
    ) -> Proof:
        """
        Capture the git working-tree status as evidence.

        Requires a grant that allows git status (filesystem read + git command).

        Returns a Proof with state PENDING (or FAILED).
        """
        claim = "Git status capture"

        request = SideEffectRequest(
            kind="git",
            action="status",
            params={},
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(claim=claim, error=result.error or "Unknown error")

        proof = create_proof(claim=claim)
        proof.scope = {"kind": "old_world_evidence", "resource_ref": "git://.", "constraints": {}}
        proof.evidence = [
            asdict(Evidence(
                description="Git working-tree status",
                data=result.data if result.data else {},
                source="git",
            ))
        ]
        return proof

    def capture_device_snapshot(
        self,
        grant_id: str,
        intent_id: str = "",
        actor_id: str = "",
    ) -> Proof:
        """
        Capture a local device resource snapshot as evidence.

        Requires a grant that allows device snapshot.

        Returns a Proof with state PENDING (or FAILED).
        """
        claim = "Device snapshot capture"

        request = SideEffectRequest(
            kind="device",
            action="snapshot",
            params={},
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(claim=claim, error=result.error or "Unknown error")

        proof = create_proof(claim=claim)
        proof.scope = {"kind": "old_world_evidence", "resource_ref": "device://localhost", "constraints": {}}
        proof.evidence = [
            asdict(Evidence(
                description="Device resource snapshot",
                data=result.data if result.data else {},
                source="device_bus",
            ))
        ]
        return proof

    def capture_api_response(
        self,
        url: str,
        method: str = "GET",
        grant_id: str = "",
        intent_id: str = "",
        actor_id: str = "",
        timeout: float | None = None,
    ) -> Proof:
        """
        Capture an HTTP API response as evidence.

        Supports GET (default) and POST. Requires a grant that allows
        network http_get or http_post.

        Returns a Proof with state PENDING (or FAILED).
        """
        if method.upper() not in ("GET", "POST"):
            raise ValueError("Only GET and POST methods are supported")

        action = "http_get" if method.upper() == "GET" else "http_post"
        claim = f"API response capture: {method.upper()} {url}"

        params: dict[str, Any] = {"url": url}
        if timeout is not None:
            params["timeout"] = timeout

        request = SideEffectRequest(
            kind="network",
            action=action,
            params=params,
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(claim=claim, error=result.error or "Unknown error")

        proof = create_proof(claim=claim)
        proof.scope = {"kind": "old_world_evidence", "resource_ref": url, "constraints": {}}
        proof.evidence = [
            asdict(Evidence(
                description=f"HTTP {method.upper()} response",
                data=result.data if result.data else {},
                source=url,
            ))
        ]
        return proof

    def capture_command(
        self,
        argv: list[str],
        grant_id: str,
        intent_id: str = "",
        actor_id: str = "",
        timeout: float | None = None,
    ) -> Proof:
        """
        Capture the execution of a shell command as evidence.

        Requires a grant that allows command execution.

        Returns a Proof with state PENDING (or FAILED).
        """
        claim = f"Command execution capture: {' '.join(argv)}"

        params: dict[str, Any] = {"argv": argv}
        if timeout is not None:
            params["timeout"] = timeout

        request = SideEffectRequest(
            kind="command",
            action="execute",
            params=params,
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(claim=claim, error=result.error or "Unknown error")

        proof = create_proof(claim=claim)
        proof.scope = {"kind": "old_world_evidence", "resource_ref": "command://.", "constraints": {}}
        proof.evidence = [
            asdict(Evidence(
                description="Command execution result",
                data=result.data if result.data else {},
                source="command_sandbox",
            ))
        ]
        return proof

    def capture_side_effect(
        self,
        kind: str,
        action: str,
        params: dict[str, Any],
        grant_id: str,
        intent_id: str = "",
        actor_id: str = "",
    ) -> Proof:
        """
        Capture an arbitrary side-effect operation as evidence.

        Requires a grant that allows the requested side-effect kind/action.

        Returns a Proof with state PENDING (or FAILED).
        """
        claim = f"Side-effect capture: {kind}.{action}"

        request = SideEffectRequest(
            kind=kind,
            action=action,
            params=params,
            grant_id=grant_id,
            intent_id=intent_id,
            actor_id=actor_id,
        )
        result = self._gateway.execute(request)

        if not result.success:
            return self._failed_proof(claim=claim, error=result.error or "Unknown error")

        proof = create_proof(claim=claim)
        proof.scope = {
            "kind": "old_world_evidence",
            "resource_ref": f"{kind}://.",
            "constraints": {},
        }
        proof.evidence = [
            asdict(Evidence(
                description=f"Side effect {kind}.{action} result",
                data=result.data if result.data else {},
                source=kind,
            ))
        ]
        return proof

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_proof(
        self,
        proof: Proof,
        verifier_id: str,
        input_data_hint: str | None = None,
    ) -> Proof:
        """
        Run a verifier against the proof's evidence and update the proof state.

        Transitions the proof from PENDING to VERIFYING and then to PASSED
        or FAILED depending on the verifier outcome. The verifier results
        are appended to the proof.

        Args:
            proof: The Proof to verify (must be in PENDING state).
            verifier_id: ID of a registered verifier in the VerifierMesh.
            input_data_hint: Optional override for the data passed to the
                             verifier as stdin. Defaults to JSON-serialized
                             proof evidence.

        Returns:
            The same Proof with updated state and verifier results.

        Raises:
            ValueError: If no VerifierMesh is configured, verification cannot
                         run, or the proof is in an invalid state.
        """
        if self._verifier_mesh is None:
            raise ValueError("No VerifierMesh configured; cannot verify proofs")

        if not verifier_id:
            raise ValueError("verifier_id is required")

        proof.start_verification()

        # Prepare input for the verifier
        if input_data_hint is not None:
            input_data = input_data_hint
        else:
            input_data = json.dumps(proof.evidence, default=str, sort_keys=True)

        try:
            run = self._verifier_mesh.run(verifier_id, input_data=input_data)
        except Exception as e:
            proof.mark_failed()
            proof.verifier_results.append(asdict(VerifierResult(
                verifier_id=verifier_id,
                passed=False,
                confidence=0.0,
                details={"error": str(e)},
            )))
            return proof

        # Create a VerifierResult from the run
        passed = run.passed
        confidence = 1.0 if passed else 0.0
        verifier_result = VerifierResult(
            verifier_id=verifier_id,
            passed=passed,
            confidence=confidence,
            details={
                "returncode": run.returncode,
                "stdout": run.stdout,
                "stderr": run.stderr,
            },
        )

        proof.add_verifier_result(verifier_result)

        if passed:
            proof.mark_passed()
        else:
            proof.mark_failed()

        return proof

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _failed_proof(self, claim: str, error: str) -> Proof:
        """Create a Proof in FAILED state to represent a failed capture."""
        proof = create_proof(claim=claim)
        proof.mark_failed()
        proof.evidence = [
            asdict(Evidence(
                description="Capture failure",
                data={"error": error},
            ))
        ]
        return proof

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def gateway(self) -> SideEffectGateway:
        return self._gateway

    @property
    def verifier_mesh(self) -> Optional[VerifierMesh]:
        return self._verifier_mesh


# Helper for dataclass asdict (available but we import it)
from dataclasses import asdict
