#!/usr/bin/env bash
# About:
#     Runs the blind agent (Claude Code, headless, default Opus 5.5) on one or more task bundles from
#     blind/prepare_blind.py, each in its own Docker container that sees ONLY that run's bundle directory:
#     TASK.md, data/X.jsonl, data/Y.jsonl, submission/. No keys, no held-out pairs, no repository, no host home.
#     Isolation:
#       - authenticated with CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`; uses your Claude plan). Per the Claude
#         Code docs this token can only make model requests: no claude.ai connectors, chats, projects or memory.
#         ANTHROPIC_API_KEY from the host is NOT passed in.
#       - fresh container user: no Claude Code settings, CLAUDE.md, memory or plugins; --safe-mode on top.
#       - tools limited to Bash, Read, Write, Edit, Glob, Grep and Agent (subagents); no WebFetch / WebSearch, no MCP.
#       - NOT enforced: the container itself has network access (Claude Code needs api.anthropic.com), so a shell
#         command could in principle reach the internet. TASK.md says there is none; score.py audits the transcript
#         for network-looking commands and reports them.
#     The full transcript, including subagents' text, is written to <blind>/logs/<run>.jsonl (outside the container's
#     view). A run whose submission/ is not empty is skipped.
# Run Instructions:
#     docker build -t abl-blind-agent blind/
#     export CLAUDE_CODE_OAUTH_TOKEN=...          # from: claude setup-token
#     bash blind/run_agent.sh ~/blind run-1 run-2 run-3 run-4
#     MODEL=claude-opus-5-5 EFFORT=high BUDGET=25 HOURS=3 bash blind/run_agent.sh ~/blind run-1
# Generates:
#     <blind>/bundle/<run>/submission/{answer.json, report.md, rule.py, ...}  (written by the agent)
#     <blind>/logs/<run>.jsonl                                                 (stream-json transcript)
set -euo pipefail
BLIND="${1:?usage: bash blind/run_agent.sh <blind dir (holding bundle/)> run-1 [run-2 ...]}"
shift
[ "$#" -ge 1 ] || { echo "name at least one run (run-1 ...)" >&2; exit 1; }
IMAGE="${IMAGE:-abl-blind-agent}"
MODEL="${MODEL:-claude-opus-5-5}"
EFFORT="${EFFORT:-high}"
BUDGET="${BUDGET:-25}"
HOURS="${HOURS:-3}"
[ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] || { echo "CLAUDE_CODE_OAUTH_TOKEN is not set: run 'claude setup-token' and export it" >&2; exit 1; }
[ -z "${ANTHROPIC_API_KEY:-}" ] || echo "note: ANTHROPIC_API_KEY is set on this machine; it is not passed into the container"
[ -d "$BLIND/bundle" ] || { echo "$BLIND/bundle not found (unpack blind-bundle.tar.gz into $BLIND)" >&2; exit 1; }
mkdir -p "$BLIND/logs"

for run in "$@"; do
    d="$BLIND/bundle/$run"
    [ -f "$d/TASK.md" ] || { echo "$d/TASK.md not found" >&2; exit 1; }
    mkdir -p "$d/submission"
    if [ -n "$(ls -A "$d/submission")" ]; then echo "[blind] $run: submission/ is not empty, skipped"; continue; fi
    log="$BLIND/logs/$run.jsonl"
    echo "[blind] $run: $MODEL, effort $EFFORT, budget \$$BUDGET, at most ${HOURS} h; transcript -> $log"
    set +e
    docker run --rm --name "abl-blind-$run" \
        -e CLAUDE_CODE_OAUTH_TOKEN \
        -e DISABLE_TELEMETRY=1 -e DISABLE_AUTOUPDATER=1 -e DISABLE_ERROR_REPORTING=1 \
        -v "$(cd "$d" && pwd)":/work \
        "$IMAGE" \
        timeout "${HOURS}h" claude -p "$(cat "$d/TASK.md")" \
            --model "$MODEL" --effort "$EFFORT" \
            --safe-mode --strict-mcp-config --mcp-config '{"mcpServers":{}}' \
            --tools "Bash,Read,Write,Edit,Glob,Grep,Agent" \
            --disallowedTools "WebFetch" "WebSearch" "mcp__*" \
            --permission-mode bypassPermissions \
            --max-budget-usd "$BUDGET" --no-session-persistence \
            --output-format stream-json --verbose --forward-subagent-text \
        > "$log" 2> "$BLIND/logs/$run.stderr"
    rc=$?
    set -e
    echo "[blind] $run: exit $rc; submission: $(ls "$d/submission" | tr '\n' ' ')"
done
