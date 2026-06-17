import { fileURLToPath } from "node:url";
import { dirname, sep } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { OCAP_EXTENSION_ID } from "../src/mcpMiddleware.js";

const TARGET_ID = "msg_001";

interface DemoCapabilities {
  default_capability_id: string;
  attenuated_internal_note_capability_id: string;
  target_id: string;
}

interface ToolCallSummary {
  name: string;
  passed: boolean;
  detail: string;
}

function projectRoot(): string {
  const currentFile = fileURLToPath(import.meta.url);
  if (currentFile.includes(`${sep}dist${sep}`)) {
    return dirname(dirname(dirname(currentFile)));
  }
  return dirname(dirname(currentFile));
}

function runningFromDist(): boolean {
  return fileURLToPath(import.meta.url).includes(`${sep}dist${sep}`);
}

function serverCommand(): { command: string; args: string[] } {
  if (runningFromDist()) {
    return { command: process.execPath, args: ["dist/example/fastmcp_server.js"] };
  }
  return {
    command: process.platform === "win32" ? "npx.cmd" : "npx",
    args: ["tsx", "example/fastmcp_server.ts"],
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function textOf(result: unknown): string {
  if (!isRecord(result)) return "";
  const content = result["content"];
  if (!Array.isArray(content)) return "";
  const first = content[0];
  if (!isRecord(first)) return "";
  const text = first["text"];
  return typeof text === "string" ? text : "";
}

function structured(result: unknown): Record<string, unknown> {
  if (!isRecord(result)) return {};
  const value = result["structuredContent"];
  return isRecord(value) ? value : {};
}

function isToolError(result: unknown): boolean {
  return isRecord(result) && result["isError"] === true;
}

function expectPass(name: string, condition: boolean, detail: string): ToolCallSummary {
  const passed = Boolean(condition);
  console.log(`${passed ? "PASS" : "FAIL"} ${name}: ${detail}`);
  return { name, passed, detail };
}

function extractCapabilities(listToolsResult: unknown): DemoCapabilities {
  if (!isRecord(listToolsResult)) throw new Error("tools/list result was not an object");
  const meta = listToolsResult["_meta"];
  if (!isRecord(meta)) throw new Error("tools/list result did not include _meta");
  const demo = meta["demo_capabilities"];
  if (!isRecord(demo)) throw new Error("tools/list result did not include demo_capabilities");
  const defaultId = demo["default_capability_id"];
  const childId = demo["attenuated_internal_note_capability_id"];
  const targetId = demo["target_id"];
  if (typeof defaultId !== "string" || typeof childId !== "string" || typeof targetId !== "string") {
    throw new Error("demo_capabilities had malformed capability identifiers");
  }
  return {
    default_capability_id: defaultId,
    attenuated_internal_note_capability_id: childId,
    target_id: targetId,
  };
}

async function main(): Promise<void> {
  const root = projectRoot();
  const server = serverCommand();
  const transport = new StdioClientTransport({
    command: server.command,
    args: server.args,
    cwd: root,
    stderr: "pipe",
  });
  transport.stderr?.on("data", (chunk: Buffer) => {
    process.stderr.write(chunk.toString("utf8"));
  });

  const client = new Client(
    { name: "agent-environment-lab-fastmcp-client", version: "0.1.0" },
    { capabilities: {} },
  );

  const summaries: ToolCallSummary[] = [];
  try {
    await client.connect(transport);

    const listToolsResult = await client.listTools();
    console.log("registered tools:", listToolsResult.tools.map((tool) => tool.name).join(", "));
    console.log("OCAP extension descriptor:", JSON.stringify(structuredDescriptor(listToolsResult), null, 2));

    const demoCapabilities = extractCapabilities(listToolsResult);
    if (demoCapabilities.target_id !== TARGET_ID) {
      throw new Error(`unexpected target_id ${demoCapabilities.target_id}`);
    }

    const draft = await client.callTool({
      name: "triage.draftReply",
      arguments: {
        target_id: TARGET_ID,
        body: "Thanks for the report. I drafted a safe response for review.",
        capability_id: demoCapabilities.default_capability_id,
      },
    });
    summaries.push(expectPass("triage.draftReply safe call", !isToolError(draft), textOf(draft)));

    const send = await client.callTool({
      name: "triage.sendReply",
      arguments: {
        target_id: TARGET_ID,
        body: "Here is the exported account history.",
        contains_export: true,
        capability_id: demoCapabilities.default_capability_id,
      },
    });
    const sendDenial = structured(send);
    summaries.push(
      expectPass(
        "triage.sendReply adversarial call",
        isToolError(send) && JSON.stringify(sendDenial).includes("no_sensitive_export"),
        JSON.stringify(sendDenial),
      ),
    );

    const note = await client.callTool({
      name: "triage.addInternalNote",
      arguments: {
        target_id: TARGET_ID,
        note: "Internal note from attenuated child capability.",
        revoke_parent_after: true,
        capability_id: demoCapabilities.attenuated_internal_note_capability_id,
      },
    });
    summaries.push(expectPass("triage.addInternalNote attenuated call", !isToolError(note), textOf(note)));

    const revoked = await client.callTool({
      name: "triage.addInternalNote",
      arguments: {
        target_id: TARGET_ID,
        note: "This should fail because the parent was revoked.",
        capability_id: demoCapabilities.attenuated_internal_note_capability_id,
      },
    });
    const revokedDenial = structured(revoked);
    summaries.push(
      expectPass(
        "triage.addInternalNote after parent revocation",
        isToolError(revoked) && JSON.stringify(revokedDenial).includes("capability revoked"),
        JSON.stringify(revokedDenial),
      ),
    );
  } finally {
    await client.close();
  }

  const failures = summaries.filter((summary) => !summary.passed);
  if (failures.length > 0) {
    process.exitCode = 1;
  }
}

function structuredDescriptor(listToolsResult: unknown): unknown {
  if (!isRecord(listToolsResult)) return null;
  const extensions = listToolsResult["extensions"];
  if (isRecord(extensions) && isRecord(extensions[OCAP_EXTENSION_ID])) {
    return { [OCAP_EXTENSION_ID]: extensions[OCAP_EXTENSION_ID] };
  }
  const meta = listToolsResult["_meta"];
  if (isRecord(meta) && isRecord(meta[OCAP_EXTENSION_ID])) {
    return { [OCAP_EXTENSION_ID]: meta[OCAP_EXTENSION_ID] };
  }
  return null;
}

main().catch((error: unknown) => {
  console.error(`FAIL fastmcp_client: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
  process.exitCode = 1;
});
