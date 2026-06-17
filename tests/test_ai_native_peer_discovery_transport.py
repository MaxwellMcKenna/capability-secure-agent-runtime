"""
Tests for peer_discovery_transport module.
"""

import json
import os
import tempfile
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    PeerRegistry,
    create_card,
    card_to_dict,
)
from agent_environment_lab.ai_native.peer_discovery_transport import (
    DEFAULT_MULTICAST_GROUP,
    DEFAULT_MULTICAST_PORT,
    DiscoveredPeer,
    LocalNetworkDiscovery,
    ManifestParseError,
    NetworkDiscoveryConfig,
    PeerDiscoveryTransport,
    PeerDiscoveryTransportResult,
    StaticPeerManifest,
    load_manifest_from_file,
    load_manifest_from_string,
    parse_manifest_json,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_card() -> AgentCard:
    return create_card(
        agent_id="test-agent-1",
        display_name="Test Agent 1",
        endpoint="http://localhost:8080",
        capabilities=["test_capability"],
        public_metadata={"version": "1.0"},
    )


@pytest.fixture
def sample_card_dict(sample_card: AgentCard) -> dict:
    return card_to_dict(sample_card)


@pytest.fixture
def peer_registry() -> PeerRegistry:
    return PeerRegistry(db_path=":memory:")


# ---------------------------------------------------------------------------
# StaticPeerManifest tests
# ---------------------------------------------------------------------------


class TestStaticPeerManifest:
    def test_parse_valid_manifest(self, sample_card_dict: dict) -> None:
        manifest_json = json.dumps({"peers": [sample_card_dict]})
        manifest = parse_manifest_json(manifest_json, source="test")
        assert len(manifest.peers) == 1
        assert manifest.peers[0].agent_id == "test-agent-1"
        assert manifest.source == "test"

    def test_parse_empty_peers(self) -> None:
        manifest_json = json.dumps({"peers": []})
        manifest = parse_manifest_json(manifest_json)
        assert len(manifest.peers) == 0

    def test_parse_missing_peers_field(self) -> None:
        manifest_json = json.dumps({})
        manifest = parse_manifest_json(manifest_json)
        assert len(manifest.peers) == 0

    def test_parse_invalid_json(self) -> None:
        with pytest.raises(ManifestParseError, match="Invalid JSON"):
            parse_manifest_json("not json", source="bad")

    def test_parse_non_dict_root(self) -> None:
        with pytest.raises(ManifestParseError, match="must be a JSON object"):
            parse_manifest_json('["list"]')

    def test_parse_peers_not_list(self) -> None:
        with pytest.raises(ManifestParseError, match="'peers' must be a list"):
            parse_manifest_json('{"peers": "not a list"}')

    def test_parse_peer_not_dict(self) -> None:
        with pytest.raises(ManifestParseError, match="peer index 0 is not a dict"):
            parse_manifest_json('{"peers": ["string"]}')

    def test_parse_peer_missing_fields(self) -> None:
        with pytest.raises(ManifestParseError, match="not a valid agent card"):
            parse_manifest_json('{"peers": [{"agent_id": "incomplete"}]}')

    def test_parse_peer_invalid_signature(self, sample_card_dict: dict) -> None:
        # Tamper with the signature
        bad_card = dict(sample_card_dict)
        bad_card["signature"] = "invalid"
        with pytest.raises(ManifestParseError, match="invalid signature"):
            parse_manifest_json(json.dumps({"peers": [bad_card]}))

    def test_load_manifest_from_string(self, sample_card_dict: dict) -> None:
        manifest_json = json.dumps({"peers": [sample_card_dict]})
        manifest = load_manifest_from_string(manifest_json)
        assert len(manifest.peers) == 1

    def test_load_manifest_from_file(self, sample_card_dict: dict) -> None:
        manifest_json = json.dumps({"peers": [sample_card_dict]})
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write(manifest_json)
            filepath = f.name
        try:
            manifest = load_manifest_from_file(filepath)
            assert len(manifest.peers) == 1
            assert manifest.source == filepath
        finally:
            os.unlink(filepath)

    def test_load_manifest_from_file_not_found(self) -> None:
        with pytest.raises(ManifestParseError, match="Cannot read manifest file"):
            load_manifest_from_file("/nonexistent/file.json")

    def test_load_manifest_from_file_invalid_json(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write("not json")
            filepath = f.name
        try:
            with pytest.raises(ManifestParseError, match="Invalid JSON"):
                load_manifest_from_file(filepath)
        finally:
            os.unlink(filepath)


# ---------------------------------------------------------------------------
# LocalNetworkDiscovery tests (with mocked sockets)
# ---------------------------------------------------------------------------


class TestLocalNetworkDiscovery:
    def test_initial_state(self) -> None:
        discovery = LocalNetworkDiscovery()
        assert discovery.get_discovered_peers() == []

    def test_reset(self) -> None:
        discovery = LocalNetworkDiscovery()
        # Manually add a peer to internal dict
        card = create_card(
            agent_id="test", display_name="T", endpoint="http://localhost:0"
        )
        peer = DiscoveredPeer(
            card=card,
            source_address=("127.0.0.1", 12345),
            received_at=time.time(),
        )
        discovery._discovered["test"] = peer
        assert len(discovery.get_discovered_peers()) == 1
        discovery.reset()
        assert discovery.get_discovered_peers() == []

    def test_parse_response_valid(self, sample_card_dict: dict) -> None:
        discovery = LocalNetworkDiscovery()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        peer = discovery._parse_response(response_data, ("127.0.0.1", 9999))
        assert peer is not None
        assert peer.card.agent_id == "test-agent-1"
        assert peer.source_address == ("127.0.0.1", 9999)

    def test_parse_response_wrong_prefix(self) -> None:
        discovery = LocalNetworkDiscovery()
        peer = discovery._parse_response(b"WRONG_PREFIX", ("127.0.0.1", 9999))
        assert peer is None

    def test_parse_response_invalid_json(self) -> None:
        discovery = LocalNetworkDiscovery()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX + b"not json"
        )
        peer = discovery._parse_response(response_data, ("127.0.0.1", 9999))
        assert peer is None

    def test_parse_response_invalid_card(self) -> None:
        discovery = LocalNetworkDiscovery()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX + b'{"bad": "data"}'
        )
        peer = discovery._parse_response(response_data, ("127.0.0.1", 9999))
        assert peer is None

    def test_parse_response_tampered_signature(self, sample_card_dict: dict) -> None:
        discovery = LocalNetworkDiscovery()
        bad_card = dict(sample_card_dict)
        bad_card["signature"] = "tampered"
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(bad_card).encode("utf-8")
        )
        peer = discovery._parse_response(response_data, ("127.0.0.1", 9999))
        assert peer is None

    def test_discover_peers_socket_error(self) -> None:
        discovery = LocalNetworkDiscovery()
        with patch.object(
            discovery, "_create_socket", side_effect=OSError("mock error")
        ):
            with pytest.raises(OSError):
                discovery.discover_peers(timeout=0.1)

    def test_discover_peers_timeout(self) -> None:
        """Test that discover_peers returns empty list on timeout."""
        discovery = LocalNetworkDiscovery()
        # Mock socket that times out immediately
        mock_sock = MagicMock()
        mock_sock.recvfrom.side_effect = socket.timeout
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=0.1)
        assert peers == []

    def test_discover_peers_with_response(self, sample_card_dict: dict) -> None:
        """Test that discover_peers collects valid responses."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        # Return one response then timeout
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            socket.timeout,
        ]
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=1.0)
        assert len(peers) == 1
        assert peers[0].card.agent_id == "test-agent-1"

    def test_discover_peers_deduplication(self, sample_card_dict: dict) -> None:
        """Test that duplicate responses are ignored."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        # Return same response twice then timeout
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            (response_data, ("192.168.1.101", 49152)),
            socket.timeout,
        ]
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=1.0)
        assert len(peers) == 1  # Deduplicated

    def test_discover_peers_with_registry(
        self, sample_card_dict: dict, peer_registry: PeerRegistry
    ) -> None:
        """Test that discovered peers are added to the registry."""
        discovery = LocalNetworkDiscovery(peer_registry=peer_registry)
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            socket.timeout,
        ]
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=1.0)
        assert len(peers) == 1
        # Check registry
        card = peer_registry.get_card("test-agent-1")
        assert card is not None
        assert card.agent_id == "test-agent-1"

    def test_discover_peers_on_peer_callback(
        self, sample_card_dict: dict
    ) -> None:
        """Test that on_peer callback is invoked."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            socket.timeout,
        ]
        callback_results: list = []

        def callback(peer: DiscoveredPeer) -> None:
            callback_results.append(peer)

        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=1.0, on_peer=callback)
        assert len(peers) == 1
        assert len(callback_results) == 1
        assert callback_results[0].card.agent_id == "test-agent-1"

    def test_discover_peers_ignores_invalid_responses(
        self, sample_card_dict: dict
    ) -> None:
        """Test that invalid responses are silently ignored."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        valid_response = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        invalid_response = b"AI_NATIVE_CARD_RESPONSE_V1:not json"
        mock_sock.recvfrom.side_effect = [
            (invalid_response, ("192.168.1.100", 49152)),
            (valid_response, ("192.168.1.101", 49152)),
            socket.timeout,
        ]
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=1.0)
        assert len(peers) == 1
        assert peers[0].card.agent_id == "test-agent-1"


# ---------------------------------------------------------------------------
# PeerDiscoveryTransport tests
# ---------------------------------------------------------------------------


class TestPeerDiscoveryTransport:
    def test_discover_network_only(
        self, sample_card_dict: dict
    ) -> None:
        """Test discovery with only network source."""
        transport = PeerDiscoveryTransport()
        # Mock network discovery to return a peer
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        card = create_card(
            agent_id="net-agent",
            display_name="Net Agent",
            endpoint="http://localhost:8081",
        )
        peer = DiscoveredPeer(
            card=card,
            source_address=("192.168.1.100", 49152),
            received_at=time.time(),
        )
        mock_network.discover_peers.return_value = [peer]
        transport._network = mock_network

        result = transport.discover(timeout=0.5)
        assert isinstance(result, PeerDiscoveryTransportResult)
        assert len(result.network_peers) == 1
        assert result.network_peers[0].card.agent_id == "net-agent"
        assert len(result.manifest_peers) == 0
        assert result.total_peers == 1

    def test_discover_manifest_only(self, sample_card_dict: dict) -> None:
        """Test discovery with only manifest source."""
        transport = PeerDiscoveryTransport()
        # Mock network discovery to return empty
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        manifest_json = json.dumps({"peers": [sample_card_dict]})
        result = transport.discover(
            timeout=0.5, manifest_sources=[manifest_json]
        )
        assert len(result.network_peers) == 0
        assert len(result.manifest_peers) == 1
        assert result.manifest_peers[0].agent_id == "test-agent-1"
        assert result.total_peers == 1

    def test_discover_manifest_from_file(
        self, sample_card_dict: dict
    ) -> None:
        """Test discovery with manifest file source."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        manifest_json = json.dumps({"peers": [sample_card_dict]})
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write(manifest_json)
            filepath = f.name
        try:
            result = transport.discover(
                timeout=0.5, manifest_sources=[filepath]
            )
            assert len(result.manifest_peers) == 1
            assert result.manifest_peers[0].agent_id == "test-agent-1"
        finally:
            os.unlink(filepath)

    def test_discover_combined(self, sample_card_dict: dict) -> None:
        """Test discovery with both network and manifest sources."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        net_card = create_card(
            agent_id="net-agent",
            display_name="Net Agent",
            endpoint="http://localhost:8081",
        )
        net_peer = DiscoveredPeer(
            card=net_card,
            source_address=("192.168.1.100", 49152),
            received_at=time.time(),
        )
        mock_network.discover_peers.return_value = [net_peer]
        transport._network = mock_network

        manifest_json = json.dumps({"peers": [sample_card_dict]})
        result = transport.discover(
            timeout=0.5, manifest_sources=[manifest_json]
        )
        assert len(result.network_peers) == 1
        assert len(result.manifest_peers) == 1
        assert result.total_peers == 2

    def test_discover_deduplication(self, sample_card_dict: dict) -> None:
        """Test that duplicate agent_ids across sources are deduplicated."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        # Network discovers the same agent as manifest
        net_card = create_card(
            agent_id="test-agent-1",
            display_name="Test Agent 1",
            endpoint="http://localhost:8080",
        )
        net_peer = DiscoveredPeer(
            card=net_card,
            source_address=("192.168.1.100", 49152),
            received_at=time.time(),
        )
        mock_network.discover_peers.return_value = [net_peer]
        transport._network = mock_network

        manifest_json = json.dumps({"peers": [sample_card_dict]})
        result = transport.discover(
            timeout=0.5, manifest_sources=[manifest_json]
        )
        # total_peers should be 1 (deduplicated)
        assert result.total_peers == 1

    def test_discover_manifest_ignores_invalid(self) -> None:
        """Test that invalid manifest sources are silently ignored."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        result = transport.discover(
            timeout=0.5,
            manifest_sources=["not json", '{"peers": "not a list"}'],
        )
        assert len(result.manifest_peers) == 0
        assert result.total_peers == 0

    def test_discover_with_registry(
        self, sample_card_dict: dict, peer_registry: PeerRegistry
    ) -> None:
        """Test that discovered peers are added to the registry."""
        transport = PeerDiscoveryTransport(peer_registry=peer_registry)
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        manifest_json = json.dumps({"peers": [sample_card_dict]})
        result = transport.discover(
            timeout=0.5, manifest_sources=[manifest_json]
        )
        assert len(result.manifest_peers) == 1
        # Check registry
        card = peer_registry.get_card("test-agent-1")
        assert card is not None
        assert card.agent_id == "test-agent-1"

    def test_get_network_discovery(self) -> None:
        """Test that get_network_discovery returns the underlying instance."""
        network = LocalNetworkDiscovery()
        transport = PeerDiscoveryTransport(network_discovery=network)
        assert transport.get_network_discovery() is network

    def test_discover_on_peer_callback(
        self, sample_card_dict: dict
    ) -> None:
        """Test that on_peer callback is passed through to network discovery."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        callback = MagicMock()
        transport.discover(timeout=0.5, on_peer=callback)
        mock_network.discover_peers.assert_called_once()
        # Check that on_peer was passed through
        _, kwargs = mock_network.discover_peers.call_args
        assert kwargs.get("on_peer") is callback


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_manifest_with_multiple_peers(self) -> None:
        """Test manifest with multiple peers."""
        card1 = create_card(
            agent_id="agent-1",
            display_name="Agent 1",
            endpoint="http://localhost:8081",
        )
        card2 = create_card(
            agent_id="agent-2",
            display_name="Agent 2",
            endpoint="http://localhost:8082",
        )
        manifest_json = json.dumps({
            "peers": [card_to_dict(card1), card_to_dict(card2)]
        })
        manifest = load_manifest_from_string(manifest_json)
        assert len(manifest.peers) == 2
        assert manifest.peers[0].agent_id == "agent-1"
        assert manifest.peers[1].agent_id == "agent-2"

    def test_manifest_with_empty_capabilities(self) -> None:
        """Test manifest with a peer that has no capabilities."""
        card = create_card(
            agent_id="no-cap-agent",
            display_name="No Cap",
            endpoint="http://localhost:8080",
            capabilities=[],
        )
        manifest_json = json.dumps({"peers": [card_to_dict(card)]})
        manifest = load_manifest_from_string(manifest_json)
        assert len(manifest.peers) == 1
        assert manifest.peers[0].capabilities == []

    def test_network_discovery_config_defaults(self) -> None:
        """Test that NetworkDiscoveryConfig has sensible defaults."""
        config = NetworkDiscoveryConfig()
        assert config.multicast_group == DEFAULT_MULTICAST_GROUP
        assert config.multicast_port == DEFAULT_MULTICAST_PORT
        assert config.ttl == 2
        assert config.timeout == 5.0
        assert config.interface_ip is None

    def test_network_discovery_custom_config(self) -> None:
        """Test custom NetworkDiscoveryConfig."""
        config = NetworkDiscoveryConfig(
            multicast_group="239.255.0.200",
            multicast_port=50000,
            ttl=4,
            timeout=10.0,
            interface_ip="192.168.1.50",
        )
        assert config.multicast_group == "239.255.0.200"
        assert config.multicast_port == 50000
        assert config.ttl == 4
        assert config.timeout == 10.0
        assert config.interface_ip == "192.168.1.50"

    def test_discover_peers_empty_result(self) -> None:
        """Test that discover_peers returns empty list when no responses."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        mock_sock.recvfrom.side_effect = socket.timeout
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            peers = discovery.discover_peers(timeout=0.1)
        assert peers == []

    def test_parse_response_empty_data(self) -> None:
        """Test parsing empty response data."""
        discovery = LocalNetworkDiscovery()
        peer = discovery._parse_response(b"", ("127.0.0.1", 9999))
        assert peer is None

    def test_parse_response_only_prefix(self) -> None:
        """Test parsing response with only prefix and no JSON."""
        discovery = LocalNetworkDiscovery()
        peer = discovery._parse_response(
            LocalNetworkDiscovery.RESPONSE_PREFIX, ("127.0.0.1", 9999)
        )
        assert peer is None

    def test_discover_peers_with_registry_error(
        self, sample_card_dict: dict
    ) -> None:
        """Test that registry errors during discovery are silently ignored."""
        peer_registry = PeerRegistry(db_path=":memory:")
        # Close the registry to cause errors
        peer_registry.close()

        discovery = LocalNetworkDiscovery(peer_registry=peer_registry)
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            socket.timeout,
        ]
        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            # Should not raise despite registry error
            peers = discovery.discover_peers(timeout=1.0)
        assert len(peers) == 1

    def test_discover_peers_callback_error(
        self, sample_card_dict: dict
    ) -> None:
        """Test that callback errors are silently ignored."""
        discovery = LocalNetworkDiscovery()
        mock_sock = MagicMock()
        response_data = (
            LocalNetworkDiscovery.RESPONSE_PREFIX
            + json.dumps(sample_card_dict).encode("utf-8")
        )
        mock_sock.recvfrom.side_effect = [
            (response_data, ("192.168.1.100", 49152)),
            socket.timeout,
        ]

        def failing_callback(peer: DiscoveredPeer) -> None:
            raise RuntimeError("callback error")

        with patch.object(discovery, "_create_socket", return_value=mock_sock):
            # Should not raise despite callback error
            peers = discovery.discover_peers(timeout=1.0, on_peer=failing_callback)
        assert len(peers) == 1

    def test_discover_manifest_ignores_nonexistent_file(self) -> None:
        """Test that nonexistent manifest files are silently ignored."""
        transport = PeerDiscoveryTransport()
        mock_network = MagicMock(spec=LocalNetworkDiscovery)
        mock_network.discover_peers.return_value = []
        transport._network = mock_network

        result = transport.discover(
            timeout=0.5,
            manifest_sources=["/nonexistent/file.json"],
        )
        assert len(result.manifest_peers) == 0
        assert result.total_peers == 0

    def test_discover_manifest_ignores_invalid_file(self) -> None:
        """Test that invalid manifest files are silently ignored."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write("not json")
            filepath = f.name
        try:
            transport = PeerDiscoveryTransport()
            mock_network = MagicMock(spec=LocalNetworkDiscovery)
            mock_network.discover_peers.return_value = []
            transport._network = mock_network

            result = transport.discover(
                timeout=0.5,
                manifest_sources=[filepath],
            )
            assert len(result.manifest_peers) == 0
            assert result.total_peers == 0
        finally:
            os.unlink(filepath)
