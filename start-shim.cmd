@echo off
rem Start the Inkling shim for Hermes. Keep this window open.
rem Tunables (all optional): INKLING_EFFORT none|minimal|low|medium|high
rem   INKLING_SYSTEM_CHARS, INKLING_HISTORY_CHARS, INKLING_TOOL_RESULT_CHARS,
rem   INKLING_READY_TIMEOUT, INKLING_MAX_ATTEMPTS, INKLING_CONTEXT
if "%INKLING_EFFORT%"=="" set INKLING_EFFORT=low
cd /d "%~dp0"
py -m shim --port 8137
