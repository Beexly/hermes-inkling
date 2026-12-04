@echo off
rem Starts the Inkling shim for Hermes at login (minimized, logs to %LOCALAPPDATA%\hermes-inkling\shim.log).
rem Remove this file to stop it starting at login.
if not exist "%LOCALAPPDATA%\hermes-inkling" mkdir "%LOCALAPPDATA%\hermes-inkling"
start "hermes-inkling-shim" /min cmd /c "py -m shim --port 8137 >> "%LOCALAPPDATA%\hermes-inkling\shim.log" 2>&1"
