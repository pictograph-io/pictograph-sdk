#!/bin/sh
# Starts `pictograph mcp`, through which an agent watches live video and makes models, with the API key
# entered for the plugin. Claude Code hands that key over as PICTOGRAPH_PLUGIN_KEY (.mcp.json); Codex and
# Antigravity CLI have none to hand over. What this is given, such as --wait 3600, the server is given.
#
# - No key entered: PICTOGRAPH_API_KEY or `pictograph login` serves, as in a terminal.
# - The installed `pictograph` runs, if it can serve MCP (the `mcp` extra); else uvx runs its own copy.
case "${PICTOGRAPH_PLUGIN_KEY:-}" in
  "" | *[!A-Za-z0-9_-]*) ;;
  *) export PICTOGRAPH_API_KEY="$PICTOGRAPH_PLUGIN_KEY" ;;
esac
unset PICTOGRAPH_PLUGIN_KEY
# Started once, never tried first: an agent that runs one question and leaves (`codex exec`) asks its model a second
# after it starts us. What cannot serve says so before it reads anything: 127 none there, 2 from before `mcp`, 6 without
# the extra. The agent's own first words are then still waiting for uvx's copy.
if command -v pictograph >/dev/null 2>&1; then
  pictograph mcp "$@"
  code=$?
  case $code in 2 | 6 | 127) ;; *) exit $code ;; esac
fi
if command -v uvx >/dev/null 2>&1; then
  exec uvx --from 'pictograph[mcp]' pictograph mcp "$@"
fi
echo "Pictograph's MCP server is not installed: pip install 'pictograph[mcp]'" >&2
exit 1
