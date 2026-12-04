@echo off
rem Start the Inkling shim for Hermes. Keep this window open.
rem Tunables (all optional): INKLING_EFFORT none|minimal|low|medium|high
rem   INKLING_SYSTEM_CHARS, INKLING_HISTORY_CHARS, INKLING_TOOL_RESULT_CHARS,
rem   INKLING_READY_TIMEOUT, INKLING_MAX_ATTEMPTS, INKLING_CONTEXT
rem Free-first: Inkling gets this many GPU-minutes per day (unused days bank for 3 days) (about $0.10/min beyond the
rem free ZeroGPU allowance); after that, or if Inkling is down, requests go to a free
rem OpenRouter model using the key already in Hermes' .env. 0 = never use Inkling.
if "%INKLING_DAILY_GPU_MIN%"=="" set INKLING_DAILY_GPU_MIN=10
if "%INKLING_EFFORT%"=="" set INKLING_EFFORT=minimal
cd /d "%~dp0"
py -m shim --port 8137
