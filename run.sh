#!/bin/zsh
# Starts the Santa server on localhost:8790 with a clean environment (no stray API keys or
# base-URL overrides). Keys come from the macOS Keychain; SANTA_* settings pass through.
cd "${0:A:h}"
UV="$(command -v uv || echo /opt/homebrew/bin/uv)"
passthru=()
for v in SANTA_BACKEND SANTA_VOICE SANTA_FAMILY_FILE SANTA_MEMORY_DIR SANTA_FAKE_TTS SANTA_API_MODEL \
         SANTA_FISH_MODEL SANTA_TTS_MODEL SANTA_CLAUDE_MODEL SANTA_ALLOWED_HOSTS; do
  [[ -n "${(P)v}" ]] && passthru+=("$v=${(P)v}")
done
exec env -i HOME="$HOME" USER="$USER" PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" LANG=en_US.UTF-8 \
  "${passthru[@]}" "$UV" run --frozen uvicorn server:app --host 127.0.0.1 --port 8790 --log-level warning
