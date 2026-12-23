#!/bin/sh
# Starts `pictograph mcp`, through which Claude watches live video and makes models, with the API key
# entered for the plugin. Claude Code hands that key over as PICTOGRAPH_PLUGIN_KEY (.mcp.json).
#
# - No key entered: PICTOGRAPH_API_KEY or `pictograph login` serves, as in a terminal.
# - The installed `pictograph` runs, if it can serve MCP (the `mcp` extra); else uvx runs its own copy.
case "${PICTOGRAPH_PLUGIN_KEY:-}" in
  "" | *[!A-Za-z0-9_-]*) ;;
  *) export PICTOGRAPH_API_KEY="$PICTOGRAPH_PLUGIN_KEY" ;;
esac
unset PICTOGRAPH_PLUGIN_KEY
# With nothing on stdin the server starts and ends: whether it can is the exit code.
if pictograph mcp </dev/null >/dev/null 2>&1; then
  exec pictograph mcp
fi
if command -v uvx >/dev/null 2>&1; then
  exec uvx --from 'pictograph[mcp]' pictograph mcp
fi
echo "Pictograph's MCP server is not installed: pip install 'pictograph[mcp]'" >&2
exit 1
