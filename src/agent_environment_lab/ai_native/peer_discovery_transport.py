"""
Peer discovery transport: local network and static peer manifests.

Provides transport-level discovery mechanisms for finding peers on the
local network via UDP multicast and from static manifest files.
"""

from __future__ import annotations

import dataclasses
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    PeerRegistry,
    card_from_dict,
    card_to_dict,
    verify_card,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MULTICAST_GROUP = "239.255.0.100"
DEFAULT_MULTICAST_PORT = 49152
DEFAULT_DISCOVERY_TIMEOUT = 5.0  # seconds
DEFAULT_TTL = 2

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PeerDiscoveryTransportError(Exception):
    """Base exception for peer discovery transport errors."""
    pass


class ManifestParseError(PeerDiscoveryTransportError):
    """Raised when a static manifest file cannot be parsed."""
    pass


class NetworkDiscoveryError(PeerDiscoveryTransportError):
    """Raised when network discovery fails."""
    pass


# ---------------------------------------------------------------------------
# Static manifest support
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticPeerManifest:
    """A static manifest describing one or more peer agent cards."""
    peers: List[AgentCard] = field(default_factory=list)
    source: str = ""


def parse_manifest_json(json_text: str, source: str = "<string>") -> StaticPeerManifest:
    """Parse a JSON manifest string into a StaticPeerManifest.

    Expected format:
    {
        "peers": [
            { <agent card dict> },
            ...
        ]
    }

    Each peer entry must be a valid agent card dictionary as produced by
    card_to_dict().

    Raises ManifestParseError if the JSON is invalid or any card is malformed.
    """
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        raise ManifestParseError(f"Invalid JSON in manifest {source!r}: {e}") from e

    if not isinstance(data, dict):
        raise ManifestParseError(f"Manifest {source!r} must be a JSON object")

    peers_data = data.get("peers", [])
    if not isinstance(peers_data, list):
        raise ManifestParseError(f"Manifest {source!r} 'peers' must be a list")

    cards: List[AgentCard] = []
    for i, entry in enumerate(peers_data):
        if not isinstance(entry, dict):
            raise ManifestParseError(
                f"Manifest {source!r} peer index {i} is not a dict"
            )
        try:
            card = card_from_dict(entry)
        except (KeyError, TypeError, ValueError) as e:
            raise ManifestParseError(
                f"Manifest {source!r} peer index {i} is not a valid agent card: {e}"
            ) from e
        if not verify_card(card):
            raise ManifestParseError(
                f"Manifest {source!r} peer index {i} has invalid signature"
            )
        cards.append(card)

    return StaticPeerManifest(peers=cards, source=source)


def load_manifest_from_string(json_text: str) -> StaticPeerManifest:
    """Load a static peer manifest from a JSON string.

    Returns a StaticPeerManifest with validated, signed agent cards.
    """
    return parse_manifest_json(json_text, source="<string>")


def load_manifest_from_file(filepath: str) -> StaticPeerManifest:
    """Load a static peer manifest from a JSON file.

    Returns a StaticPeerManifest with validated, signed agent cards.
    """
    try:
        with open(filepath, "r") as f:
            json_text = f.read()
    except OSError as e:
        raise ManifestParseError(f"Cannot read manifest file {filepath!r}: {e}") from e
    return parse_manifest_json(json_text, source=filepath)


# ---------------------------------------------------------------------------
# Local network discovery (UDP multicast)
# ---------------------------------------------------------------------------


@dataclass
class NetworkDiscoveryConfig:
    """Configuration for local network peer discovery."""
    multicast_group: str = DEFAULT_MULTICAST_GROUP
    multicast_port: int = DEFAULT_MULTICAST_PORT
    ttl: int = DEFAULT_TTL
    timeout: float = DEFAULT_DISCOVERY_TIMEOUT
    interface_ip: Optional[str] = None  # bind to specific interface


@dataclass
class DiscoveredPeer:
    """A peer discovered via network discovery."""
    card: AgentCard
    source_address: Tuple[str, int]
    received_at: float  # time.time()


class LocalNetworkDiscovery:
    """UDP multicast-based local network peer discovery.

    Sends a discovery probe and listens for agent card responses.
    Uses a simple request/response protocol over UDP multicast.
    """

    PROBE_MESSAGE = b"AI_NATIVE_DISCOVERY_PROBE_V1"
    RESPONSE_PREFIX = b"AI_NATIVE_CARD_RESPONSE_V1:"

    def __init__(
        self,
        config: Optional[NetworkDiscoveryConfig] = None,
        peer_registry: Optional[PeerRegistry] = None,
    ) -> None:
        self._config = config or NetworkDiscoveryConfig()
        self._peer_registry = peer_registry
        self._lock = threading.Lock()
        self._discovered: Dict[str, DiscoveredPeer] = {}  # agent_id -> peer

    def discover_peers(
        self,
        timeout: Optional[float] = None,
        on_peer: Optional[Callable[[DiscoveredPeer], None]] = None,
    ) -> List[DiscoveredPeer]:
        """Send a discovery probe and collect responses.

        Args:
            timeout: How long to wait for responses (defaults to config.timeout).
            on_peer: Optional callback invoked for each discovered peer.

        Returns:
            List of DiscoveredPeer instances collected during the discovery window.

        Raises:
            NetworkDiscoveryError: If socket setup fails.
        """
        effective_timeout = timeout if timeout is not None else self._config.timeout
        sock = self._create_socket()
        try:
            self._send_probe(sock)
            return self._collect_responses(sock, effective_timeout, on_peer)
        finally:
            sock.close()

    def _create_socket(self) -> socket.socket:
        """Create and configure a UDP multicast socket."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # Allow multiple listeners on the same port
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass

            # Bind to the multicast port on all interfaces (or specific interface)
            bind_addr = self._config.interface_ip or "0.0.0.0"
            sock.bind((bind_addr, self._config.multicast_port))

            # Join the multicast group
            mreq = struct.pack(
                "4sl",
                socket.inet_aton(self._config.multicast_group),
                socket.INADDR_ANY,
            )
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

            # Set TTL for outgoing multicast packets
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, self._config.ttl)

            # Set timeout for blocking operations
            sock.settimeout(effective_timeout := self._config.timeout)

            return sock
        except OSError as e:
            raise NetworkDiscoveryError(f"Failed to create multicast socket: {e}") from e

    def _send_probe(self, sock: socket.socket) -> None:
        """Send the discovery probe to the multicast group."""
        try:
            sock.sendto(
                self.PROBE_MESSAGE,
                (self._config.multicast_group, self._config.multicast_port),
            )
        except OSError as e:
            raise NetworkDiscoveryError(f"Failed to send probe: {e}") from e

    def _collect_responses(
        self,
        sock: socket.socket,
        timeout: float,
        on_peer: Optional[Callable[[DiscoveredPeer], None]] = None,
    ) -> List[DiscoveredPeer]:
        """Collect responses within the timeout window."""
        start = time.time()
        results: List[DiscoveredPeer] = []
        seen_ids: set = set()

        while True:
            remaining = timeout - (time.time() - start)
            if remaining <= 0:
                break

            sock.settimeout(remaining)
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                break
            except OSError:
                break

            peer = self._parse_response(data, addr)
            if peer is None:
                continue

            # Deduplicate by agent_id
            if peer.card.agent_id in seen_ids:
                continue
            seen_ids.add(peer.card.agent_id)

            with self._lock:
                self._discovered[peer.card.agent_id] = peer

            if self._peer_registry is not None:
                try:
                    self._peer_registry.import_card(peer.card)
                except Exception:
                    pass  # Silently ignore registry errors during discovery

            if on_peer is not None:
                try:
                    on_peer(peer)
                except Exception:
                    pass  # Silently ignore callback errors

            results.append(peer)

        return results

    def _parse_response(
        self, data: bytes, addr: Tuple[str, int]
    ) -> Optional[DiscoveredPeer]:
        """Parse a response into a DiscoveredPeer, or None if invalid."""
        if not data.startswith(self.RESPONSE_PREFIX):
            return None

        json_bytes = data[len(self.RESPONSE_PREFIX):]
        try:
            card_dict = json.loads(json_bytes.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

        if not isinstance(card_dict, dict):
            return None

        try:
            card = card_from_dict(card_dict)
        except (KeyError, TypeError, ValueError):
            return None

        if not verify_card(card):
            return None

        return DiscoveredPeer(
            card=card,
            source_address=addr,
            received_at=time.time(),
        )

    def get_discovered_peers(self) -> List[DiscoveredPeer]:
        """Return all peers discovered since the last reset."""
        with self._lock:
            return list(self._discovered.values())

    def reset(self) -> None:
        """Clear all discovered peers."""
        with self._lock:
            self._discovered.clear()


# ---------------------------------------------------------------------------
# Combined peer discovery transport
# ---------------------------------------------------------------------------


@dataclass
class PeerDiscoveryTransportResult:
    """Result of a peer discovery transport operation."""
    network_peers: List[DiscoveredPeer] = field(default_factory=list)
    manifest_peers: List[AgentCard] = field(default_factory=list)
    total_peers: int = 0


class PeerDiscoveryTransport:
    """Combined peer discovery transport supporting local network and static manifests.

    Provides a unified interface for discovering peers via:
    - UDP multicast on the local network
    - Static peer manifest files or strings
    """

    def __init__(
        self,
        network_discovery: Optional[LocalNetworkDiscovery] = None,
        peer_registry: Optional[PeerRegistry] = None,
    ) -> None:
        self._network = network_discovery or LocalNetworkDiscovery(
            peer_registry=peer_registry
        )
        self._peer_registry = peer_registry

    def discover(
        self,
        timeout: Optional[float] = None,
        manifest_sources: Optional[List[str]] = None,
        on_peer: Optional[Callable[[DiscoveredPeer], None]] = None,
    ) -> PeerDiscoveryTransportResult:
        """Run discovery from all configured sources.

        Args:
            timeout: Timeout for network discovery in seconds.
            manifest_sources: List of file paths or JSON strings.
                             Strings starting with '{' are treated as JSON.
                             Others are treated as file paths.
            on_peer: Optional callback for each network-discovered peer.

        Returns:
            PeerDiscoveryTransportResult with discovered peers.
        """
        # Network discovery
        network_peers = self._network.discover_peers(
            timeout=timeout, on_peer=on_peer
        )

        # Static manifest discovery
        manifest_peers: List[AgentCard] = []
        if manifest_sources:
            for source in manifest_sources:
                try:
                    if source.strip().startswith("{"):
                        manifest = load_manifest_from_string(source)
                    else:
                        manifest = load_manifest_from_file(source)
                    for card in manifest.peers:
                        if self._peer_registry is not None:
                            try:
                                self._peer_registry.import_card(card)
                            except Exception:
                                pass
                        manifest_peers.append(card)
                except ManifestParseError:
                    # Silently skip invalid manifests
                    pass

        # Deduplicate: manifest peers override network peers with same agent_id
        seen_ids: set = set()
        for peer in network_peers:
            seen_ids.add(peer.card.agent_id)
        for card in manifest_peers:
            if card.agent_id not in seen_ids:
                seen_ids.add(card.agent_id)

        return PeerDiscoveryTransportResult(
            network_peers=network_peers,
            manifest_peers=manifest_peers,
            total_peers=len(seen_ids),
        )

    def get_network_discovery(self) -> LocalNetworkDiscovery:
        """Return the underlying LocalNetworkDiscovery instance."""
        return self._network
