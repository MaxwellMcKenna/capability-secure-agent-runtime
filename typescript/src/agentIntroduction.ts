import { randomBytes } from "node:crypto";
import { CapabilityGate, CapabilityToken } from "./capabilities.js";
import { AgentIdentity, AgentIdentityStore, AttestationRecord, attestationPayload, utcNow, verifyJson } from "./agentIdentity.js";

export interface IntroductionRequest {
  agent_id: string;
  public_key: string;
  attestation_chain: AttestationRecord[];
  intent: Record<string, unknown>;
  nonce: string;
  created_at: string;
  signature: string;
}

export interface IntroductionResponse {
  responder_id: string;
  request_nonce: string;
  accepted: boolean;
  reason: string | null;
  capability_token: CapabilityToken | null;
  created_at: string;
  signature: string;
}

export class IntroductionService {
  readonly audit: { kind: string; ts: string; data: Record<string, unknown> }[] = [];
  private readonly seenNonces = new Set<string>();

  constructor(readonly store: AgentIdentityStore, readonly gate: CapabilityGate) {}

  makeRequest(agentId: string, intent: Record<string, unknown>, options: { attestations?: AttestationRecord[]; nonce?: string } = {}): IntroductionRequest {
    const identity = this.must(agentId);
    const request: IntroductionRequest = {
      agent_id: agentId,
      public_key: identity.public_key.toString("hex"),
      attestation_chain: options.attestations ?? identity.attestation_chain,
      intent: { ...intent },
      nonce: options.nonce ?? randomBytes(16).toString("hex"),
      created_at: utcNow(),
      signature: "",
    };
    request.signature = identity.sign(requestPayload(request));
    this.record("introduction_request_signed", { agent_id: agentId, nonce: request.nonce });
    return request;
  }

  verifyRequest(request: IntroductionRequest, rejectReplay = true): [boolean, string] {
    const publicKey = Buffer.from(request.public_key, "hex");
    if (rejectReplay && this.seenNonces.has(request.nonce)) return [false, "nonce replayed"];
    if (!verifyJson(requestPayload(request), request.signature, publicKey)) return [false, "request signature invalid"];
    const known = this.store.lookup(request.agent_id);
    if (known !== null && !known.public_key.equals(publicKey) && !this.store.verificationKeys(request.agent_id).some((key) => key.equals(publicKey))) {
      return [false, "public key does not match identity store"];
    }
    for (const record of request.attestation_chain) {
      if (record.attestee_id !== request.agent_id) return [false, "attestation attestee mismatch"];
      if (!this.store.verifyAttestation(record)) return [false, "attestation verification failed"];
    }
    if (rejectReplay) this.seenNonces.add(request.nonce);
    return [true, "ok"];
  }

  respond(responderId: string, request: IntroductionRequest, options: { accept?: boolean; reason?: string | null; ttl_seconds?: number } = {}): IntroductionResponse {
    const responder = this.must(responderId);
    const [ok, why] = this.verifyRequest(request);
    const accepted = options.accept === undefined ? ok : options.accept && ok;
    let token: CapabilityToken | null = null;
    if (accepted) {
      const targetIds = request.intent["target_ids"];
      token = this.gate.issue({
        subject: request.agent_id,
        adapter: String(request.intent["adapter"] ?? responder.default_audience ?? "*"),
        allowed_actions: stringArray(request.intent["allowed_actions"] ?? request.intent["actions"], ["*"]),
        granted_capabilities: stringArray(request.intent["granted_capabilities"], []),
        target_ids: Array.isArray(targetIds) ? targetIds.map(String) : null,
        caveats: stringArray(request.intent["caveats"], []),
        ttl_seconds: Number(request.intent["ttl_seconds"] ?? options.ttl_seconds ?? 3600),
        aud: request.intent["aud"] === undefined ? null : String(request.intent["aud"]),
      });
      this.store.addCapability(request.agent_id, token.token_id);
    }
    const response: IntroductionResponse = {
      responder_id: responderId,
      request_nonce: request.nonce,
      accepted,
      reason: accepted ? null : options.reason ?? why,
      capability_token: token,
      created_at: utcNow(),
      signature: "",
    };
    response.signature = responder.sign(responsePayload(response));
    this.record("introduction_response_signed", { responder_id: responderId, accepted, token_id: token?.token_id ?? null });
    return response;
  }

  verifyResponse(response: IntroductionResponse): [boolean, string] {
    const responder = this.store.lookup(response.responder_id);
    if (responder === null) return [false, "unknown responder"];
    if (!responder.verify(responsePayload(response), response.signature)) return [false, "response signature invalid"];
    if (response.accepted && response.capability_token === null) return [false, "accepted response missing capability token"];
    return [true, "ok"];
  }

  attenuateToSubagent(parentAgentId: string, subagentId: string, parentTokenId: string, options: { allowed_actions?: string[]; caveats?: string[]; ttl_seconds?: number | null } = {}): CapabilityToken {
    this.must(parentAgentId);
    this.must(subagentId);
    const narrowed = this.gate.attenuate(parentTokenId, {
      allowed_actions: options.allowed_actions,
      add_caveats: options.caveats ?? [`delegated_by:${parentAgentId}`],
      ttl_seconds: options.ttl_seconds,
    });
    const token = this.gate.issue({
      subject: subagentId,
      adapter: narrowed.adapter,
      allowed_actions: narrowed.allowed_actions,
      granted_capabilities: narrowed.granted_capabilities,
      target_ids: narrowed.target_ids,
      caveats: narrowed.caveats,
      expires_at: narrowed.expires_at,
      parent_id: parentTokenId,
      token_id: narrowed.token_id,
    });
    this.store.addCapability(subagentId, token.token_id);
    this.record("capability_attenuated", { from: parentAgentId, to: subagentId, token_id: token.token_id });
    return token;
  }

  private must(agentId: string): AgentIdentity {
    const identity = this.store.lookup(agentId);
    if (identity === null) throw new Error(`unknown agent: ${agentId}`);
    return identity;
  }

  private record(kind: string, data: Record<string, unknown>): void {
    this.audit.push({ kind, ts: utcNow(), data });
  }
}

export function requestPayload(request: IntroductionRequest): Record<string, unknown> {
  return {
    agent_id: request.agent_id,
    public_key: request.public_key,
    attestation_chain: request.attestation_chain.map((record) => ({ ...attestationPayload(record), signature: record.signature })),
    intent: request.intent,
    nonce: request.nonce,
    created_at: request.created_at,
  };
}

export function responsePayload(response: IntroductionResponse): Record<string, unknown> {
  return {
    responder_id: response.responder_id,
    request_nonce: response.request_nonce,
    accepted: response.accepted,
    reason: response.reason,
    capability_token: response.capability_token,
    created_at: response.created_at,
  };
}

function stringArray(value: unknown, fallback: string[]): string[] {
  return Array.isArray(value) ? value.map(String) : fallback;
}

