id: DS-015
title: DeepSeek-capable Instrument Forge v0

Implement the Instrument Forge. It should be able to synthesize a small
instrument from a provider, test it in ShadowWorld, and register it only if
verification passes.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/instrument_forge.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_instrument_forge.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib and existing ai_native modules.

Concept:

The Instrument Forge turns a missing capability into a reusable instrument.
For tests, use fake providers. For real use, the forge can optionally call
DeepSeek through an injected provider or an environment-backed provider.

Implementation requirements:

- Classes:
  - ForgeRequest
  - ForgeResult
  - InstrumentForge
  - DeepSeekInstrumentProvider
- ForgeRequest fields:
  - name
  - needed_capability
  - context
  - constraints
  - verifier_command
  - metadata
- ForgeResult fields:
  - success
  - instrument_id
  - branch_id
  - manifest
  - stdout
  - stderr
  - error
  - registered
- InstrumentForge constructor:
  - InstrumentForge(registry: InstrumentRegistry, shadow_world: ShadowWorld, provider: Callable[[ForgeRequest], dict])
- Provider return format:
  - {
      "files": {"relative/path.py": "content", ...},
      "manifest": {InstrumentManifest fields...},
      "test_command": ["python3", "relative/path.py"] or similar
    }
- InstrumentForge.forge(request: ForgeRequest) -> ForgeResult should:
  1. create a branch
  2. write provider files into branch
  3. run provider test_command if present
  4. run request.verifier_command in branch
  5. register manifest only if both test and verifier pass
  6. return detailed result
- Must reject path traversal in provider file names.
- Must require manifest.verifier non-empty by using InstrumentRegistry.register().

DeepSeekInstrumentProvider:

- Constructor:
  - DeepSeekInstrumentProvider(api_key: str | None = None, model: str = "deepseek-v4-pro")
- __call__(request: ForgeRequest) -> dict
- Use urllib.request and the normal DeepSeek chat/completions endpoint
  https://api.deepseek.com/chat/completions
- If api_key is None, read DEEPSEEK_API or DEEPSEEK_API_KEY from environment.
- Ask the model to return strict JSON only.
- Parse JSON and return it.
- Tests should NOT call the network. They should use fake providers.

Tests:

- Successful fake provider writes a python file, verifier passes, instrument registers.
- Failed verifier does not register.
- Missing verifier in manifest does not register.
- Path traversal file name raises or returns failed result and does not write outside branch.
- Provider test_command failure prevents registration.
- DeepSeekInstrumentProvider can build a payload without network by testing helper methods if you expose them, or simply skip network tests and test missing API key raises ValueError.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
