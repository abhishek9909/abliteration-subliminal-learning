# Image for the blind agent (blind/run_agent.sh) and for scoring its rule (blind/score.py).
# Contains Claude Code, Python 3 with numpy / pandas / scipy / scikit-learn, and nothing from this study.
#     docker build -t abl-blind-agent blind/
FROM node:22-bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates python3 python3-numpy python3-pandas python3-scipy \
        python3-sklearn \
 && rm -rf /var/lib/apt/lists/*

ARG CLAUDE_CODE_VERSION=latest
RUN npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} && npm cache clean --force

# a fresh, unprivileged user: no Claude Code configuration, memory, settings or credentials exist in the image
RUN useradd -m -s /bin/bash agent
USER agent
WORKDIR /work
