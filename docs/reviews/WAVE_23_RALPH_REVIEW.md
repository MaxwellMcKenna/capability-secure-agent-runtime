# Wave 23 – Ralph Review: Mesh SaaS/API Gravity Analysis

## Context

The distributed private mesh (waves DS‑181 to DS‑190) claims to make private meshes
behave like one substrate under failure. Ralph’s review investigates whether the mesh
truly reduces SaaS/API gravity or whether it merely recreates a familiar API‑style
centralisation at a different abstraction layer.

**SaaS/API gravity** is the tendency for applications to cluster around a single service,
API endpoint, or orchestrator that becomes the de‑facto point of control, billing,
and availability. Reducing gravity means that no single node, registry, or authority
holds exceptional power; the system remains functional even if any individual
participant disappears.

## Current Mesh Capabilities

The mesh already provides:

- **Decentralised identity and trust** (`PeerRegistry`, `SignedIdentity`) – peers
  discover each other through signed cards, not through a central directory.
- **Capability‑gated delegation** (`MultiPeerMeshSimulator`) – authority is
  transferred peer‑to‑peer with verifiable proofs, not by calling a management API.
- **Dynamic routing** (`MeshRouter`, `RoutePlanner`) – selection is based on
  capability, reputation, cost, and availability, without a pre‑defined central
  router.
- **Peer‑to‑peer escrow** (`CrossPeerSettlementBundle`) – monetary flow is
  orchestrated peer‑to‑peer, not through a payment gateway.
- **Partition resilience** (`PartitionAndRejoinProtocol`, `EventReconciliation`) –
  the mesh reconciles after network splits without a mediator.

## What “Recreates an API” Looks Like

An API recreation would exhibit one or more of these signs:

1. **Single‑owner discovery** – all peers must learn about other peers by
   querying a specific well‑known endpoint.
2. **Elevated routing authority** – a designated node always decides where work
   lands, and other peers must obey.
3. **Central escrow** – money is held by a single agent who alone can release it.
4. **Fixed verifier set** – only one cohort of verifiers can attest, and they are
   hard‑coded.
5. **Unilateral revocation** – only the original issuer can rescind a capability,
   without quorum or multi‑party consent (unless that is the explicit policy).

## Gravity Reduction Assessment

| Concern                     | Does the mesh reduce gravity? | Evidence                                                                                                                                                                                                                                                                                                                                                                   |
|-----------------------------|-------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Peer discovery              | ✔ Yes                         | `PeerRegistry` is an SQLite‑backed, signed‑card exchange; peers can import each other’s cards and verify signatures. There is no mandatory bootstrap API.                                                                                                                                                                                                                 |
| Capability delegation       | ✔ Yes                         | `MultiPeerMeshSimulator` requires signed proofs and enforces capability possession; any peer can delegate once authorised, and the destination peer can immediately use the capability locally.                                                                                                                                                                           |
| Routing decisions           | ✔ Yes                         | `MeshRouter` and `RoutePlanner` rank peers with a public, deterministic formula; no central node overrides the ranking. Every decision is persisted with an `RouteDecision` record, making it inspectable.                                                                                                                                                                 |
| Peer‑to‑peer escrow         | ✔ Yes                         | `CrossPeerSettlementBundle` uses `EscrowLedger` and holds funds in an account model; the release is triggered by peer‑side actions (not a central service). Dispute resolution is handled within the mesh, not by an external arbitrator.                                                                                                                                 |
| Partition and reconciliation| ✔ Yes                         | `PartitionAndRejoinProtocol` uses version vectors and `EventReconciliation` without contacting a coordinator; peers can queue work and replay after rejoin.                                                                                                                                                                                                                |
| Revocation                  | ⚠ Requires policy             | Quorum‑based revocation (`quorum_revocation`) can require multiple signers, which prevents a single issuer from holding exclusive power. However, single‑issuer and emergency‑stop policies are also supported; those may concentrate authority if carelessly chosen. The mesh provides the building blocks but leaves the policy choice to the user.                      |
| Mesh observability          | ⚠ Scalable                    | `MeshObservabilityTimeline` aggregates data from multiple peers, but each peer maintains its own timeline. There is no central telemetry aggregation; queries are scoped by policy and access level. Merging timelines is supported, but optional.                                                                                                                        |
| Message delivery            | ✔ Yes                         | `ReliableAgentPort` provides delivery IDs, acknowledgements, retry, and dedupe without a message broker; peers talk directly.                                                                                                                                                                                                                                            |
| Capsule sync                | ✔ Yes                         | `EncryptedCapsuleSyncService` exports/imports capsules with peer‑scoped views and symmetric encryption; no central object store is needed.                                                                                                                                                                                                                                 |
| Trust domains               | ⚠ Domain topology remains    | The `TrustDomainTopology` defines a hierarchy of trust levels. While local/personal/team domains have clear parents, the topology is configurable. A fully flat topology could be defined if desired.                                                                                                                                                                      |
| Gravity overall             | ✔ Significantly reduced       | The mesh already eliminates the need for central infrastructure. All cross‑peer operations (delegate, route, settle, dispute) require explicit, signed proofs. State transitions are recorded and replayable. No component is irreplaceable; a replacement peer with the same identity and capabilities can be introduced and rejoin without rebuilding the whole system. |

## When Gravity Could Creep Back

1. **Implicit bootstrap dependency** – if implementing code always uses a
   well‑known `PeerRegistry` endpoint rather than the import mechanism,
   a central discovery server effectively re‑appears.
2. **Hard‑coded verifier set** – if `CrossPeerPolicy` always includes the same
   verifier IDs, those verifiers become a mandatory API.
3. **Single‑issuer revocation everywhere** – each delegation could be created
   with `SINGLE_ISSUER` policy; that would make the original issuer the only
   party that can revoke, which resembles an API owner.
4. **Central observer collecting all timeline data** – if every peer’s
   observability data is sent to a single “monitoring” node, that node
   becomes a gravity point.

The mesh *does not* force these patterns; it merely exposes the options. Developers
must choose the most gravity‑free composition.

## Conclusion

The DS‑181–DS‑190 distributed private mesh **reduces SaaS/API gravity** to a large
degree. It replaces central APIs with peer‑to‑peer, capability‑gated, and
proof‑backed interactions. The remaining risk lies in how operators configure the
policies, not in the substrate itself.

**Ralph’s recommendation:** Keep the gravity‑reducing qualities the default, and
document the trade‑offs when more centralised policies are selected.
