@echo off
setlocal
set "ROOT=%~dp0"
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"
if not defined AI00_ENGINE_WEB_DIR set "AI00_ENGINE_WEB_DIR=%ROOT%src\web"
cd /d "%ROOT%"
"%ROOT%target\release\ai00-engine.exe" serve --preset "%ROOT%serve.preset.toml" %*
