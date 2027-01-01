@echo off
setlocal
cd /d "%~dp0"
uv run --no-sync python -u -I -X utf8 -m envi %*
