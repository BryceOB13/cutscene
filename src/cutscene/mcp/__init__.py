"""The MCP server over stdio (module X1).

``cutscene mcp`` serves the registry's tools to an MCP client, with the agent
guide as a prompt and the edl/1 and style/1 schemas, packs' briefs and render
receipts as resources. Everything lives in :mod:`cutscene.mcp.server`; this
package imports nothing at start, so ``import cutscene.mcp`` never needs the
``mcp`` extra.
"""
